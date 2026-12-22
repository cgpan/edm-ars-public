"""Figures get a sidecar, and captions are computed from it (section 2.3, F10/F11).

The released p1j paper illustrated the defect this module exists to prevent:
Table 1 ranked the StackingEnsemble as the best model, but the two figures
plotted the RandomForest, and both their captions and the surrounding prose
called the plotted model "the best model". The calibration numbers reported
"for the best model" on p. 31 were in fact the RandomForest's. Nothing in the
pipeline held the figure, its caption and the model together, so a reader
could see the contradiction and no check could.

The contract is:

* every figure has a sidecar, fig_<stem>.json, recording the model it plots,
  the estimand, the binning, the plotted values, n and (for a confusion
  matrix) the decision threshold;
* the Writer is given the caption generated from the sidecar and must use it
  verbatim; prose may only describe the figure through sidecar keys/values;
* check_figure_contract() is the deterministic read-only check the release
  track calls. It emits code 'figure_caption_mismatch' when the caption or
  the figure's prose names a different model/estimand than the sidecar,
  states a binning the sidecar contradicts, or asserts a trend the plotted
  values contradict.

When the Analyst records no metadata for a figure, the sidecar says so
(model: null) and the Writer is forbidden to make model-specific or
value-specific claims about it. A caption that does so anyway is a
'figure_caption_mismatch' too: the claim has no artifact behind it.

The module is deliberately deterministic and offline: no LLM, no network,
no image OCR. Figure rules that live inside a PNG (titles drawn in the image,
continuous tick marks on a confusion matrix) are caught at the source when
the generated analysis code survives in the run directory; the rest are
caught by the sidecar contract and by the Analyst prompt.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from typing import Any, Iterable, Optional

from src import dataset_texts
from src import raw_codes

__all__ = [
    "FIGURE_MISMATCH_CODE",
    "ESTIMANDS",
    "BINNING_SCHEMES",
    "build_sidecar",
    "build_sidecars",
    "write_sidecars",
    "read_sidecars",
    "caption_for",
    "validate_sidecars",
    "scan_figure_source",
    "figure_source_findings",
    "reconcile_figures",
    "figure_caption_mismatch_findings",
    "table_title_row_mismatches",
    "check_figure_contract",
    "model_variants",
    "model_equivalent",
    "find_model_mentions",
    "figure_key",
    "sidecar_filename",
    # Phase 1e display plan + APA captions
    "FAMILIES",
    "DEFAULT_DISPLAY_PLANS",
    "REQUIRED_DISPLAYS_BY_SPEC",
    "spec_family",
    "default_plan",
    "required_displays_for",
    "appendix_displays_for",
    "required_display_ids",
    "display_plan",
    "display_entries",
    "caption_title_for",
    "caption_note_for",
    "apa_caption_parts",
    "figure_number_map",
    # Phase 1f section 4.1 producer registry + 4.5 display citations
    "DISPLAY_PRODUCER_REGISTRY",
    "LEGACY_DISPLAY_ALIASES",
    "ANALYST_DISPLAY_DATA_CONTRACT",
    "display_producer_registry",
    "display_producer",
    "FIGURE_LABEL_CONTRACT",
    "figure_label_contract",
    "figure_label_contract_errors",
    "display_registry_errors",
    "validate_display_registry",
    "analyst_display_contract",
    "analyst_display_contract_block",
    "display_requirement_status",
    "display_availability",
    "classified_display_retry",
    "display_citation_for",
]

#: The one fail-closed code the release track consumes. Sub-reasons travel in
#: the 'kind' field so the code itself stays stable.
FIGURE_MISMATCH_CODE = "figure_caption_mismatch"

#: The estimand vocabulary the Analyst records and the Writer may describe.
ESTIMANDS: tuple[str, ...] = (
    "calibration_curve",
    "confusion_matrix",
    "roc_curves",
    "roc_pr_curves",
    "precision_recall_curve",
    "feature_importance",
    "partial_dependence",
    "residual_plot",
    "other",
)

#: Binning vocabulary. "equal_width" is the defect F11 exposed: the caption
#: said deciles (equal frequency) while the plot used 10 equal-width bins.
BINNING_SCHEMES: tuple[str, ...] = (
    "equal_width",
    "equal_frequency",
    "custom",
    "none",
)

_ESTIMAND_ALIASES = {
    "calibration": "calibration_curve",
    "calibrationcurve": "calibration_curve",
    "calibration_plot": "calibration_curve",
    "reliability": "calibration_curve",
    "reliability_diagram": "calibration_curve",
    "confusion": "confusion_matrix",
    "confusionmatrix": "confusion_matrix",
    "roc": "roc_curves",
    "roc_curve": "roc_curves",
    "roc_curves": "roc_curves",
    "roc_pr": "roc_pr_curves",
    "roc_pr_curves": "roc_pr_curves",
    "roc_and_pr": "roc_pr_curves",
    "precision_recall": "precision_recall_curve",
    "precisionrecall": "precision_recall_curve",
    "pr_curve": "precision_recall_curve",
    "shap": "feature_importance",
    "shap_summary": "feature_importance",
    "shap_importance": "feature_importance",
    "feature_importance": "feature_importance",
    "importance": "feature_importance",
    "pdp": "partial_dependence",
    "partial_dependence": "partial_dependence",
    "residual": "residual_plot",
    "residuals": "residual_plot",
    "residual_plot": "residual_plot",
    "other": "other",
}

_SCHEME_ALIASES = {
    "equal_width": "equal_width",
    "equalwidth": "equal_width",
    "equal-width": "equal_width",
    "uniform": "equal_width",
    "equal_frequency": "equal_frequency",
    "equalfrequency": "equal_frequency",
    "equal-frequency": "equal_frequency",
    "quantile": "equal_frequency",
    "quantiles": "equal_frequency",
    "decile": "equal_frequency",
    "deciles": "equal_frequency",
    "custom": "custom",
    "none": "none",
    "": "none",
}

#: Keywords that commit a caption/sentence to an estimand.
_ESTIMAND_KEYWORDS: dict[str, tuple[str, ...]] = {
    "calibration_curve": (
        r"calibration\s+(?:curve|plot|diagram)",
        r"reliability\s+diagram",
        r"calibration\b",
    ),
    "confusion_matrix": (r"confusion\s+matrix", r"confusion\b"),
    "roc_curves": (r"\broc\b", r"receiver\s+operating\s+characteristic"),
    "precision_recall_curve": (
        r"precision[\s\u2013-]+recall\s+curve",
        r"pr[\s-]?curve",
    ),
    "feature_importance": (r"\bshap\b", r"feature\s+importances?\b"),
    "partial_dependence": (r"partial[\s-]+dependence", r"\bpdp\b"),
    "residual_plot": (r"\bresiduals?\b",),
}

#: Sentence patterns that make a quantitative claim about a figure.
_TREND_CLAIM = re.compile(
    r"(?:largest|greatest|biggest|widest|steepest|sharpest|most\s+(?:pronounced|visible))"
    r"(?P<between>[^.]{0,180}?)(?P<where>low|high)[-\s]probability",
    re.IGNORECASE,
)
_TREND_CLAIM_REVERSED = re.compile(
    r"(?P<where>low|high)[-\s]probability"
    r"(?P<between>[^.]{0,180}?)(?:largest|greatest|biggest|widest|steepest|sharpest)",
    re.IGNORECASE,
)
_TOP_BIN_CLAIM = re.compile(
    r"(?:top|highest|upper|last)\s+(?:probability\s+)?bin", re.IGNORECASE
)
_BEST_MODEL_PHRASE = re.compile(
    r"\bbest[-\s](?:performing[-\s])?(?:model|classifier)\b",
    re.IGNORECASE,
)
_DECILE_WORD = re.compile(r"\b(?:deciles?|quantiles?)\b", re.IGNORECASE)
_EQUAL_FREQ_WORD = re.compile(r"equal[-\s](?:frequency|sized)", re.IGNORECASE)
_EQUAL_WIDTH_WORD = re.compile(r"equal[-\s]width", re.IGNORECASE)
_BIN_COUNT = re.compile(r"\b(\d{1,3})\s+(?:equal[-\s]width\s+)?bins?\b", re.IGNORECASE)

_INCLUDEGRAPHICS = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
_FIGURE_ENV = re.compile(r"\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}", re.DOTALL)
_CAPTION = re.compile(r"\\caption\{([^{}]*)\}")
_LABEL = re.compile(r"\\label\{(fig:[^}]+)\}")
_REF_USE = re.compile(r"\\ref\{(fig:[^}]+)\}")

_NON_FIGURE_PREFIXES = ("lsar_", "_tmp", "thumb_", "paper", "display_preview")
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".pdf")

#: Files a sandboxed or host-executed analysis may leave its generated code in.
_SOURCE_CANDIDATES = (
    "_generated_script.py",
    "analysis_code.py",
    "analyst_generated.py",
    "figures_code.py",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _read_text(path: str) -> Optional[str]:
    for enc in ("utf-8", "latin-1"):
        try:
            with open(path, encoding=enc) as fh:
                return fh.read()
        except UnicodeDecodeError:
            continue
        except OSError:
            return None
    return None


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _display_text_module() -> Any:
    """The prose-owned display-sentence helpers (src.display_text), or None."""
    try:
        from . import display_text as module
    except ImportError:  # pragma: no cover - flat import path for scripts
        try:
            import display_text as module  # type: ignore[no-redef]
        except ImportError:
            return None
    return module


def _output_dir(run_dir: str) -> str:
    run_dir = os.path.abspath(str(run_dir))
    nested = os.path.join(run_dir, "output")
    return nested if os.path.isdir(nested) else run_dir


def sidecar_filename(figure_file: str) -> str:
    """calibration_curve.png -> fig_calibration_curve.json."""
    return "fig_" + figure_key(figure_file) + ".json"


def figure_key(figure_file: str) -> str:
    """The stem a sidecar, label and prompt entry are keyed by."""
    stem = os.path.basename(str(figure_file or ""))
    if "." in stem:
        stem = stem.rsplit(".", 1)[0]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "figure"


def model_variants(name: str) -> set[str]:
    """Every spelling a paper may plausibly use for one canonical model name.

    The registry/table spelling is canonical (StackingEnsemble); a sentence
    that writes "Stacking Ensemble" is still naming that model.
    """
    name = str(name or "").strip()
    if not name:
        return set()
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    variants = {name, spaced}
    variants.add(spaced.replace(" ", "-"))
    variants.add(spaced.replace(" ", "_"))
    if "_" in name:
        variants.add(name.replace("_", " "))
        variants.add(name.replace("_", ""))
    # The class key and the written-out display label are the same model: a
    # sidecar says "Stacking ensemble" while the Writer's key table says
    # "StackingEnsemble". Comparing only the literal spelling made
    # figure_caption_mismatch fire on 4 of 6 production hits (harness labels,
    # 2026-11-03) when the figure and the text named the same model.
    parts = [part for part in re.split(r"[\s_-]+", spaced) if part]
    if len(parts) > 1:
        pascal = "".join(part[:1].upper() + part[1:] for part in parts)
        camel = parts[0].lower() + "".join(part[:1].upper() + part[1:] for part in parts[1:])
        variants.add(pascal)
        variants.add(camel)
        variants.add(" ".join(parts).lower())
        variants.add("-".join(parts).lower())
        variants.add("_".join(parts).lower())
    return {v for v in variants if v}


_MODEL_MENTION_CACHE: dict[tuple[str, str], re.Pattern[str]] = {}


def _mention_pattern(variant: str) -> re.Pattern[str]:
    key = ("mention", variant)
    if key not in _MODEL_MENTION_CACHE:
        _MODEL_MENTION_CACHE[key] = re.compile(
            r"(?<![A-Za-z])" + re.escape(variant) + r"(?![A-Za-z])"
        )
    return _MODEL_MENTION_CACHE[key]


def find_model_mentions(text: str, names: Iterable[str]) -> list[str]:
    """Canonical model names named in *text* (spelling variants accepted)."""
    hits: set[str] = set()
    for name in names:
        for variant in model_variants(name):
            if _mention_pattern(variant).search(text or ""):
                hits.add(str(name))
                break
    return sorted(hits)


def _model_identity_key(name: Any) -> str:
    """The spelling-insensitive identity of a model label.

    "StackingEnsemble" (the class key in results.all_models) and "Stacking
    ensemble" (the written-out display label in a sidecar) are the same model;
    comparing their literal spellings made figure_caption_mismatch fire on
    captions that agreed with the figure (4 of 6 production hits, harness
    labels 2026-11-03).
    """
    key = re.sub(r"[^a-z0-9]+", "", str(name or "").lower())
    for class_key, display in _FALLBACK_MODEL_NAMES.items():
        if key in {
            re.sub(r"[^a-z0-9]+", "", class_key.lower()),
            re.sub(r"[^a-z0-9]+", "", display.lower()),
        }:
            return re.sub(r"[^a-z0-9]+", "", display.lower())
    return key


def model_equivalent(first: Any, second: Any) -> bool:
    """True when two model spellings name the same model."""
    if str(first or "").strip() == str(second or "").strip():
        return True
    key = _model_identity_key(first)
    return bool(key) and key == _model_identity_key(second)


def _latex_escape(text: Any) -> str:
    value = str(text if text is not None else "")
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
    return value


def _fmt_count(value: Any) -> str:
    number = _num(value)
    return f"{int(round(number)):,}" if number is not None else "--"


def _fmt_probability(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "--"
    text = f"{number:.2f}"
    if text.startswith("0."):
        text = text[1:]
    elif text.startswith("-0."):
        text = "-" + text[2:]
    return text


def _fmt_value(value: Any) -> str:
    number = _num(value)
    if number is None:
        return str(value) if value not in (None, "") else "--"
    if abs(number) <= 1.0:
        return _fmt_probability(number)
    return f"{number:g}"


def _normalize_estimand(value: Any, figure_file: str = "") -> str:
    raw = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    if raw in _ESTIMAND_ALIASES:
        return _ESTIMAND_ALIASES[raw]
    if raw in ESTIMANDS:
        return raw
    inferred = infer_estimand(figure_file)
    return inferred if inferred != "other" else "other"


def _normalize_binning(value: Any) -> Optional[dict[str, Any]]:
    if value is None:
        return None
    if isinstance(value, str):
        scheme = _SCHEME_ALIASES.get(value.strip().lower(), "none")
        return {"scheme": scheme, "n_bins": None}
    if not isinstance(value, dict):
        return None
    binning: dict[str, Any] = {}
    scheme_raw = str(value.get("scheme") or value.get("type") or "").strip().lower()
    scheme = _SCHEME_ALIASES.get(scheme_raw.replace(" ", "_"), "none")
    binning["scheme"] = scheme
    n_bins = value.get("n_bins", value.get("bins", value.get("n")))
    number = _num(n_bins)
    binning["n_bins"] = int(number) if number is not None and number > 0 else None
    if value.get("equal_width") is True and binning["n_bins"]:
        binning["scheme"] = "equal_width"
    if value.get("equal_frequency") is True and binning["n_bins"]:
        binning["scheme"] = "equal_frequency"
    return binning


def infer_estimand(figure_file: str) -> str:
    """The estimand a figure name implies, when the Analyst recorded none."""
    stem = figure_key(figure_file).lower()
    rules = (
        ("calibration", "calibration_curve"),
        ("reliability", "calibration_curve"),
        ("confusion", "confusion_matrix"),
        ("roc", "roc_curves"),
        ("precision_recall", "precision_recall_curve"),
        ("pr_curve", "precision_recall_curve"),
        ("shap", "feature_importance"),
        ("feature_importance", "feature_importance"),
        ("importance", "feature_importance"),
        ("pdp", "partial_dependence"),
        ("partial_dependence", "partial_dependence"),
        ("residual", "residual_plot"),
    )
    for token, estimand in rules:
        if token in stem:
            return estimand
    return "other"


# ---------------------------------------------------------------------------
# Metadata normalisation
# ---------------------------------------------------------------------------


def _metadata_map(results: Optional[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Normalise the Analyst's figure metadata, whatever shape it took.

    Accepted forms:
    * results["figures_metadata"]: list of records, one per figure;
    * results["figure_metadata"]: mapping file -> record;
    * results["figures"]: list/mapping of records (legacy).
    """
    results = results if isinstance(results, dict) else {}
    raw: Any = None
    for key in ("figures_metadata", "figure_metadata", "figures"):
        if key in results:
            raw = results.get(key)
            break
    records: list[dict[str, Any]] = []
    if isinstance(raw, list):
        records = [r for r in raw if isinstance(r, dict)]
    elif isinstance(raw, dict):
        for filename, record in raw.items():
            if isinstance(record, dict):
                merged = dict(record)
                merged.setdefault("file", filename)
                records.append(merged)
    normalised: dict[str, dict[str, Any]] = {}
    for record in records:
        filename = os.path.basename(str(record.get("file") or record.get("filename") or ""))
        if not filename:
            continue
        entry = dict(record)
        entry["file"] = filename
        entry["estimand"] = _normalize_estimand(entry.get("estimand"), filename)
        entry["binning"] = _normalize_binning(entry.get("binning"))
        model = entry.get("model")
        entry["model"] = str(model).strip() if isinstance(model, str) and model.strip() else None
        models = entry.get("models")
        if isinstance(models, list):
            entry["models"] = [str(m) for m in models if str(m).strip()]
        else:
            entry["models"] = None
        entry["threshold"] = _num(entry.get("threshold"))
        n = _num(entry.get("n"))
        entry["n"] = int(n) if n is not None else None
        labels = entry.get("class_labels")
        if isinstance(labels, list):
            entry["class_labels"] = [str(x) for x in labels]
        normalised[filename] = entry
    return normalised


# ---------------------------------------------------------------------------
# Sidecar construction
# ---------------------------------------------------------------------------


def _base_sidecar(figure_file: str, row: dict[str, Any], data_report: dict[str, Any]) -> dict[str, Any]:
    n_test = _num(data_report.get("n_test")) if isinstance(data_report, dict) else None
    return {
        "schema_version": "1.0",
        "file": figure_file,
        "sidecar": sidecar_filename(figure_file),
        "label": "fig:" + figure_key(figure_file),
        "model": row.get("model"),
        "models": row.get("models"),
        "estimand": row.get("estimand") or infer_estimand(figure_file),
        "binning": row.get("binning"),
        "values": row.get("values"),
        "class_labels": row.get("class_labels"),
        "n": row.get("n") if row.get("n") is not None else (int(n_test) if n_test else None),
        "threshold": row.get("threshold"),
        "x_label": row.get("x_label"),
        "y_label": row.get("y_label"),
        "source": row.get("source") or "unavailable",
        "recorded": bool(row.get("recorded")),
        "title_in_image": bool(row.get("title_in_image")),
    }


def _confusion_matrix_threshold(results: dict[str, Any]) -> Optional[float]:
    """The threshold an inferred confusion-matrix sidecar (and its caption) states.

    Phase 1j batch 47: a decision_threshold block is read the tables' guarded
    way (src.decision_thresholds.global_threshold): only a training record
    that every model carries, never a criterion block. A block that fails
    the guard gives None, as a block always did; a number is read as before.
    """
    value = results.get("decision_threshold")
    if isinstance(value, dict) and value:
        try:
            from src.decision_thresholds import global_threshold

            found = global_threshold(results)
        except Exception:  # noqa: BLE001 - no threshold rather than a wrong one
            found = None
        if found is not None and found[1] == "results.decision_threshold.threshold":
            return found[0]
        return None
    return _num(
        value
        or results.get("classification_threshold")
        or (results.get("meta") or {}).get("decision_threshold")
    )


def _set_threshold_printed(
    sidecar: dict[str, Any], results: dict[str, Any], data_report: dict[str, Any]
) -> None:
    """Batch 47 after its diff review: when a confusion matrix's threshold is
    the run's one threshold (src.decision_thresholds.global_threshold), the
    sidecar records it as numbers.tex prints that key, and the caption prints
    that form, the form the model-performance table's note prints ("0.30",
    not ".30"). Any other threshold keeps the caption's own format."""
    try:
        from src.decision_thresholds import global_threshold_printed

        printed = global_threshold_printed(results, data_report, sidecar.get("threshold"))
    except Exception:  # noqa: BLE001 - the caption keeps its own format
        printed = None
    if printed:
        sidecar["threshold_printed"] = printed


def build_sidecar(
    figure_file: str,
    results: Optional[dict[str, Any]] = None,
    data_report: Optional[dict[str, Any]] = None,
    *,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """One sidecar for one figure.

    The Analyst's recorded metadata wins. When it is absent, only quantities
    the other artifacts already hold are inferred (an ROC legend's AUCs from
    all_models, a SHAP figure's model from shap_model); a model that cannot be
    established stays None and the Writer is told not to name one.
    """
    results = results if isinstance(results, dict) else {}
    data_report = data_report if isinstance(data_report, dict) else {}
    filename = os.path.basename(str(figure_file))
    meta = dict(metadata or {})
    models_map = (
        results.get("all_models") if isinstance(results.get("all_models"), dict) else {}
    )
    base = _base_sidecar(filename, meta, data_report)
    estimand = base["estimand"]

    if meta:
        base["source"] = str(meta.get("source") or "analyst_metadata")
        base["recorded"] = True
        model = base["model"]
        if estimand == "confusion_matrix" and isinstance(model, str) and model in models_map:
            row = models_map[model]
            cm = row.get("confusion_matrix") if isinstance(row, dict) else None
            if isinstance(cm, dict) and base["values"] is None:
                base["values"] = {
                    "tn": cm.get("tn"),
                    "fp": cm.get("fp"),
                    "fn": cm.get("fn"),
                    "tp": cm.get("tp"),
                    "labels": cm.get("labels"),
                }
                base["class_labels"] = [str(x) for x in (cm.get("labels") or [])] or None
        if estimand == "confusion_matrix":
            _set_threshold_printed(base, results, data_report)
        return _with_caption(base)

    # -- inference from the run artifacts ---------------------------------
    base["source"] = "results_inference"
    if estimand == "calibration_curve":
        calibration = results.get("calibration")
        if isinstance(calibration, dict):
            model = calibration.get("model")
            if isinstance(model, str) and model.strip():
                base["model"] = model.strip()
            binning = _normalize_binning(
                {
                    "scheme": calibration.get("binning_scheme"),
                    "n_bins": calibration.get("n_bins"),
                }
            )
            if binning and binning.get("n_bins"):
                base["binning"] = binning
            bins = calibration.get("bins")
            if isinstance(bins, list) and bins:
                base["values"] = bins
            n = _num(calibration.get("n"))
            if n is not None:
                base["n"] = int(n)
            base["threshold"] = _num(calibration.get("threshold"))
    elif estimand == "confusion_matrix":
        model = results.get("confusion_matrix_model")
        if isinstance(model, str) and model in models_map:
            base["model"] = model
            row = models_map.get(model)
            cm = row.get("confusion_matrix") if isinstance(row, dict) else None
            if isinstance(cm, dict):
                base["values"] = {
                    "tn": cm.get("tn"),
                    "fp": cm.get("fp"),
                    "fn": cm.get("fn"),
                    "tp": cm.get("tp"),
                    "labels": cm.get("labels"),
                }
                base["class_labels"] = [str(x) for x in (cm.get("labels") or [])] or None
        base["threshold"] = _confusion_matrix_threshold(results)
        _set_threshold_printed(base, results, data_report)
    elif estimand == "roc_curves":
        if models_map:
            base["models"] = sorted(models_map)
            base["values"] = {
                name: {"auc": row.get("auc")}
                for name, row in models_map.items()
                if isinstance(row, dict) and _num(row.get("auc")) is not None
            }
    elif estimand == "precision_recall_curve":
        models = [
            name
            for name, row in models_map.items()
            if isinstance(row, dict) and _num(row.get("pr_auc")) is not None
        ]
        if models:
            base["models"] = sorted(models)
            base["values"] = {
                name: {"pr_auc": models_map[name].get("pr_auc")} for name in models
            }
    elif estimand == "feature_importance":
        model = results.get("shap_model")
        if isinstance(model, str) and model.strip():
            base["model"] = model.strip()
        features = results.get("top_features")
        if isinstance(features, list) and features:
            base["values"] = features
    elif estimand == "residual_plot":
        model = results.get("best_model")
        if isinstance(model, str) and model.strip():
            base["model"] = model.strip()
    return _with_caption(base)


def _with_caption(sidecar: dict[str, Any]) -> dict[str, Any]:
    sidecar["caption"] = _caption_for_legacy(sidecar)
    return sidecar


def _figure_files(
    output_dir: str,
    results: Optional[dict[str, Any]],
    figures: Optional[Iterable[str]] = None,
) -> list[str]:
    results = results if isinstance(results, dict) else {}
    ordered: list[str] = []

    not_est_stems: set[str] = set()
    if isinstance(results, dict):
        try:
            from src.itr_contract import contract_not_estimable

            not_est_stems = {str(k) for k in contract_not_estimable(results)}
        except Exception:  # noqa: BLE001
            not_est_stems = set()

    def add(value: Any) -> None:
        if not value:
            return
        name = os.path.basename(str(value))
        if not name.lower().endswith(_IMAGE_SUFFIXES):
            return
        if os.path.splitext(name)[0] in not_est_stems:
            return
        if name not in ordered:
            ordered.append(name)

    for figure in figures or ():
        add(figure)
    for figure in results.get("figures_generated") or []:
        add(figure)
    if isinstance(results.get("figures_metadata"), list):
        for record in results["figures_metadata"]:
            if isinstance(record, dict):
                add(record.get("file"))
    try:
        for name in sorted(os.listdir(output_dir)):
            if name.lower().endswith(_IMAGE_SUFFIXES) and not name.startswith(
                _NON_FIGURE_PREFIXES
            ):
                add(name)
    except OSError:
        pass
    return ordered


def build_sidecars(
    output_dir: str,
    results: Optional[dict[str, Any]] = None,
    data_report: Optional[dict[str, Any]] = None,
    *,
    figures: Optional[Iterable[str]] = None,
    prefer_disk: bool = True,
) -> list[dict[str, Any]]:
    """One sidecar per figure, from recorded metadata or artifact inference.

    Existing fig_<stem>.json files win when *prefer_disk* is true: they are
    what the Writer saw, so checking them checks the Writer's contract.
    """
    results = results if isinstance(results, dict) else {}
    data_report = data_report if isinstance(data_report, dict) else {}
    metadata = _metadata_map(results)
    on_disk: dict[str, dict[str, Any]] = {}
    if prefer_disk:
        for sidecar in read_sidecars(output_dir):
            filename = os.path.basename(str(sidecar.get("file") or ""))
            if filename:
                on_disk[filename] = sidecar
    sidecars: list[dict[str, Any]] = []
    for filename in _figure_files(output_dir, results, figures):
        if filename in on_disk:
            sidecar = dict(on_disk[filename])
            sidecar.setdefault("recorded", True)
            sidecar.setdefault("source", "recorded_sidecar")
            if not sidecar.get("caption"):
                sidecar["caption"] = _caption_for_legacy(sidecar)
            sidecars.append(sidecar)
            continue
        sidecars.append(build_sidecar(filename, results, data_report, metadata=metadata.get(filename)))
    return sidecars


def write_sidecars(output_dir: str, sidecars: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Persist fig_<stem>.json next to the PNGs. Idempotent."""
    written: list[dict[str, Any]] = []
    for sidecar in sidecars:
        filename = os.path.basename(str(sidecar.get("file") or ""))
        if not filename:
            continue
        payload = dict(sidecar)
        payload.setdefault("file", filename)
        payload["sidecar"] = sidecar_filename(filename)
        payload["caption"] = payload.get("caption") or caption_for(payload)
        path = os.path.join(output_dir, payload["sidecar"])
        try:
            os.makedirs(output_dir, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, default=str)
        except OSError:
            continue
        written.append(payload)
    return written


def read_sidecars(output_dir: str) -> list[dict[str, Any]]:
    """Read every fig_*.json in *output_dir* (missing dir -> [])."""
    sidecars: list[dict[str, Any]] = []
    try:
        names = sorted(os.listdir(output_dir))
    except OSError:
        return sidecars
    for name in names:
        if not (name.startswith("fig_") and name.endswith(".json")):
            continue
        payload = _read_json(os.path.join(output_dir, name))
        if isinstance(payload, dict):
            payload.setdefault("sidecar", name)
            sidecars.append(payload)
    return sidecars


# ---------------------------------------------------------------------------
# Captions, generated from the sidecar only
# ---------------------------------------------------------------------------


def _model_phrase(sidecar: dict[str, Any]) -> str:
    model = sidecar.get("model")
    models = sidecar.get("models")
    if isinstance(model, str) and model.strip():
        return f" for {_latex_escape(model.strip())}"
    if isinstance(models, list) and models:
        names = [_latex_escape(str(m)) for m in models if str(m).strip()]
        if len(names) == 1:
            return f" for {names[0]}"
        if len(names) <= 3:
            return " for " + ", ".join(names[:-1]) + " and " + names[-1]
        return " for the candidate models (" + ", ".join(names) + ")"
    return ""


def _binning_phrase(sidecar: dict[str, Any]) -> Optional[str]:
    binning = sidecar.get("binning")
    if not isinstance(binning, dict):
        return None
    n_bins = _num(binning.get("n_bins"))
    scheme = str(binning.get("scheme") or "none")
    if scheme == "none" and n_bins is None:
        return None
    if scheme == "equal_width":
        scheme_text = "equal-width"
    elif scheme == "equal_frequency":
        scheme_text = "equal-frequency"
    elif scheme == "custom":
        scheme_text = "custom"
    else:
        scheme_text = ""
    if n_bins:
        count = int(n_bins)
        if scheme_text:
            return f"{count} {scheme_text} bins"
        return f"{count} bins"
    return f"{scheme_text} bins" if scheme_text else None


def _finish_caption(caption: str, n_phrase: str) -> str:
    return caption.rstrip(".") + n_phrase + "."


def _caption_for_legacy(sidecar: dict[str, Any]) -> str:
    """The Phase 1c/1d one-line caption (kept for caption regeneration).

    It names the model only when the sidecar records one, and it never says
    'the best model'.
    """
    sidecar = sidecar if isinstance(sidecar, dict) else {}
    estimand = _normalize_estimand(sidecar.get("estimand"), str(sidecar.get("file") or ""))
    model_phrase = _model_phrase(sidecar)
    n_phrase = ""
    n = _num(sidecar.get("n"))
    if n is not None:
        n_phrase = f" (n = {int(n):,})"
    values = sidecar.get("values")
    binning_phrase = _binning_phrase(sidecar)

    if estimand == "calibration_curve":
        caption = f"Calibration curve{model_phrase} on the held-out test split."
        if binning_phrase:
            caption += (
                f" Predicted probabilities are grouped into {binning_phrase}; "
                "observed non-completion is plotted against the mean predicted "
                "probability in each bin."
            )
        elif isinstance(values, list) and values:
            caption += (
                " Observed non-completion is plotted against the mean predicted "
                "probability in each bin."
            )
        else:
            caption += " Observed non-completion is plotted against predicted probability."
        return _finish_caption(caption, n_phrase)

    if estimand == "confusion_matrix":
        threshold = _num(sidecar.get("threshold"))
        printed = sidecar.get("threshold_printed")
        if not isinstance(printed, str) or not printed.strip():
            printed = _fmt_probability(threshold)
        threshold_phrase = (
            f" at a decision threshold of {printed}"
            if threshold is not None
            else " at the analysis's decision threshold"
        )
        caption = f"Confusion matrix{model_phrase}{threshold_phrase} on the held-out test split."
        class_labels = sidecar.get("class_labels")
        if isinstance(class_labels, list) and class_labels:
            labels = ", ".join(_latex_escape(label) for label in class_labels)
            caption += (
                f" Rows are observed classes ({labels}) and columns are predicted "
                "classes; cells report counts."
            )
        else:
            caption += " Rows are observed classes and columns are predicted classes."
        return _finish_caption(caption, n_phrase)

    if estimand == "roc_curves":
        caption = (
            f"Receiver operating characteristic curves{model_phrase} on the held-out "
            "test split."
        )
        if isinstance(values, dict) and values:
            caption += " Areas under the curve are reported in the figure legend."
        return _finish_caption(caption, n_phrase)

    if estimand == "precision_recall_curve":
        caption = (
            f"Precision\u2013recall curves{model_phrase} on the held-out test split."
        )
        return _finish_caption(caption, n_phrase)

    if estimand == "feature_importance":
        caption = f"Feature importance{model_phrase} on the held-out test split."
        return _finish_caption(caption, n_phrase)

    if estimand == "partial_dependence":
        caption = f"Partial dependence plot{model_phrase} on the held-out test split."
        return _finish_caption(caption, n_phrase)

    if estimand == "residual_plot":
        caption = f"Residual plot{model_phrase} on the held-out test split."
        return _finish_caption(caption, n_phrase)

    stem = figure_key(sidecar.get("file"))
    readable = stem.replace("_", " ").strip().capitalize() or "Figure"
    caption = f"{readable}{model_phrase}."
    return caption + n_phrase + "."


# ---------------------------------------------------------------------------
# Sidecar validation (Analyst contract)
# ---------------------------------------------------------------------------


def validate_sidecars(
    sidecars: Iterable[dict[str, Any]],
    *,
    results: Optional[dict[str, Any]] = None,
    output_dir: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Check the sidecar shape the Analyst was told to produce.

    These findings are for the Analyst contract and for the Writer's
    restrictions; they are not the release fail-closed code. The release code
    is emitted only by reconcile_figures().
    """
    results = results if isinstance(results, dict) else {}
    models_map = results.get("all_models") if isinstance(results.get("all_models"), dict) else {}
    allowed_models = set(models_map)
    for key in ("best_model", "best_single_model", "shap_model", "confusion_matrix_model"):
        value = results.get(key)
        if isinstance(value, str) and value:
            allowed_models.add(value)
    findings: list[dict[str, Any]] = []

    def add(code: str, message: str, figure: str, snippet: str = "", severity: str = "major") -> None:
        findings.append(
            {
                "code": code,
                "severity": severity,
                "message": message,
                "snippet": snippet,
                "artifact": sidecar_filename(figure) if figure else "",
                "figure": figure,
            }
        )

    required = ("file", "model", "estimand", "binning", "values", "n", "threshold")
    for sidecar in sidecars:
        if not isinstance(sidecar, dict):
            continue
        figure = os.path.basename(str(sidecar.get("file") or ""))
        for key in required:
            if key not in sidecar:
                add(
                    "FIGURE_SIDECAR_MISSING_KEY",
                    f"figure sidecar for {figure} lacks required key {key!r}",
                    figure,
                )
        estimand = _normalize_estimand(sidecar.get("estimand"), figure)
        if str(sidecar.get("estimand") or "") not in ESTIMANDS and estimand == "other":
            add(
                "FIGURE_ESTIMAND_UNKNOWN",
                f"{figure}: estimand {sidecar.get('estimand')!r} is not in the vocabulary",
                figure,
            )
        model = sidecar.get("model")
        # Phase 1e sidecars (schema 2.x, source plot_helpers) write the model
        # out in prose ("Stacking ensemble") and keep the artifact key in
        # model_key; they are authoritative through figure_metadata_missing.
        schema_2 = str(sidecar.get("schema_version") or "").startswith("2")
        if isinstance(model, str) and model and model not in allowed_models and not schema_2:
            add(
                "FIGURE_MODEL_UNKNOWN",
                f"{figure}: model {model!r} is not a key in results.all_models",
                figure,
            )
        if sidecar.get("title_in_image") is True or (not schema_2 and sidecar.get("title")):
            add(
                "FIGURE_TITLE_IN_IMAGE_DECLARED",
                f"{figure}: metadata declares a title drawn inside the image; "
                "the APA title belongs in the caption",
                figure,
            )
        recorded = bool(sidecar.get("recorded"))
        if recorded and estimand in (
            "calibration_curve",
            "confusion_matrix",
            "feature_importance",
            "residual_plot",
        ):
            if not (isinstance(model, str) and model.strip()):
                add(
                    "FIGURE_MODEL_UNRECORDED",
                    f"{figure}: metadata records no model for a model-specific estimand",
                    figure,
                )
        n = sidecar.get("n")
        if n is not None and (_num(n) is None or float(n) < 0):
            add("FIGURE_N_INVALID", f"{figure}: n is not a non-negative count", figure)
        if estimand == "calibration_curve":
            binning = sidecar.get("binning")
            if recorded and not isinstance(binning, dict):
                add(
                    "FIGURE_BINNING_UNRECORDED",
                    f"{figure}: calibration figure metadata records no binning",
                    figure,
                )
            elif isinstance(binning, dict):
                scheme = str(binning.get("scheme") or "none")
                if scheme not in BINNING_SCHEMES:
                    add(
                        "FIGURE_BINNING_UNKNOWN",
                        f"{figure}: binning scheme {scheme!r} is not in the vocabulary",
                        figure,
                    )
                n_bins = _num(binning.get("n_bins"))
                values = sidecar.get("values")
                if isinstance(values, list):
                    if n_bins is not None and len(values) != int(n_bins):
                        add(
                            "FIGURE_BIN_COUNT_MISMATCH",
                            f"{figure}: binning says {int(n_bins)} bins but "
                            f"{len(values)} bin rows are recorded",
                            figure,
                        )
                    for index, row in enumerate(values):
                        if not isinstance(row, dict):
                            add(
                                "FIGURE_VALUES_MALFORMED",
                                f"{figure}: calibration bin {index} is not a record",
                                figure,
                            )
                            continue
                        predicted = _num(row.get("predicted", row.get("mean_predicted")))
                        observed = _num(row.get("observed", row.get("fraction_positive")))
                        if predicted is None or observed is None:
                            add(
                                "FIGURE_VALUES_MALFORMED",
                                f"{figure}: bin {index} lacks numeric predicted/observed",
                                figure,
                            )
                        elif not (0.0 <= predicted <= 1.0 and 0.0 <= observed <= 1.0):
                            add(
                                "FIGURE_VALUES_RANGE",
                                f"{figure}: bin {index} predicted/observed outside [0, 1]",
                                figure,
                            )
        if estimand == "confusion_matrix":
            threshold = _num(sidecar.get("threshold"))
            if recorded and threshold is None:
                add(
                    "FIGURE_THRESHOLD_UNRECORDED",
                    f"{figure}: confusion matrix metadata records no decision threshold",
                    figure,
                )
            labels = sidecar.get("class_labels")
            if isinstance(labels, list) and labels:
                if any(_num(label) is not None for label in labels):
                    add(
                        "FIGURE_CLASS_LABELS_NUMERIC",
                        f"{figure}: class labels are numeric ({labels}); the axes must "
                        "carry the class labels, not continuous ticks",
                        figure,
                    )
            else:
                add(
                    "FIGURE_CLASS_LABELS_MISSING",
                    f"{figure}: no class labels recorded for the confusion matrix axes",
                    figure,
                )
            values = sidecar.get("values")
            if isinstance(values, dict):
                matrix = values.get("matrix")
                if isinstance(matrix, list):
                    size = len(labels) if isinstance(labels, list) and labels else 2
                    shaped = (
                        len(matrix) == size
                        and all(isinstance(row, list) and len(row) == size for row in matrix)
                    )
                    if not shaped:
                        add(
                            "FIGURE_VALUES_MALFORMED",
                            f"{figure}: confusion matrix values are not {size}x{size}",
                            figure,
                        )
        if output_dir:
            path = os.path.join(output_dir, figure)
            if figure and not os.path.exists(path):
                add(
                    "FIGURE_FILE_MISSING",
                    f"{figure}: the figure file the sidecar describes is absent",
                    figure,
                )
    return findings


# ---------------------------------------------------------------------------
# Generated-source scan (figure rules that only exist in code)
# ---------------------------------------------------------------------------


def _source_line(code: str, match: re.Match[str]) -> str:
    start = code.rfind("\n", 0, match.start()) + 1
    end = code.find("\n", match.end())
    end = len(code) if end == -1 else end
    return code[start:end].strip()[:240]


_SET_TITLE = re.compile(
    r"(?:\.set_title|\.suptitle|\bplt\.title|\bfig\.suptitle)\s*\(", re.IGNORECASE
)
_CONFUSION_TICK_RANGE = re.compile(
    r"set_[xy]ticks\s*\(\s*(?:np\.)?(?:arange|linspace)\s*\(|"
    r"set_[xy]ticks\s*\(\s*\[?\s*-\s*0?\.5",
    re.IGNORECASE,
)
_HEATMAP_CALL = re.compile(r"sns\.heatmap\s*\(|\bimshow\s*\(", re.IGNORECASE)
_HEATMAP_LABELS = re.compile(r"xticklabels\s*=|set_xticklabels\s*\(", re.IGNORECASE)
_LEGEND_RAW_FORMAT = re.compile(
    r"legend\s*\(|label\s*=\s*f?[\"'][^\"']*\{[^}]*:\.([0-9]+)f\}", re.IGNORECASE
)


def scan_figure_source(
    code: str,
    *,
    figures: Optional[Iterable[str]] = None,
) -> list[dict[str, Any]]:
    """Deterministic scan of analysis code for the section 2.3 figure rules.

    Only runs when the generated code survived in the run artifacts (the
    sandbox normally discards it, the host fallback writes
    _generated_script.py). Two forbidden patterns:

    * a title drawn inside the image (APA puts it in the caption);
    * a confusion matrix drawn on a continuous axis (imshow/heatmap with
      numeric ticks instead of class labels).
    """
    code = code or ""
    findings: list[dict[str, Any]] = []

    def add(code_name: str, message: str, snippet: str, severity: str = "major") -> None:
        findings.append(
            {
                "code": code_name,
                "severity": severity,
                "message": message,
                "snippet": snippet,
                "artifact": "figure_source",
            }
        )

    if not re.search(r"savefig|\.png|figure\s*\(", code):
        return findings

    title_match = _SET_TITLE.search(code)
    if title_match:
        add(
            "FIGURE_TITLE_IN_IMAGE",
            "generated code draws a title inside the image; the APA title belongs "
            "in the caption, not on the canvas",
            _source_line(code, title_match),
        )

    if re.search(r"confusion", code, re.IGNORECASE):
        tick_match = _CONFUSION_TICK_RANGE.search(code)
        if tick_match:
            add(
                "FIGURE_CONFUSION_AXIS_CONTINUOUS",
                "confusion matrix is drawn on continuous tick positions "
                "(-0.5 ... 1.5); the axes must be labelled with the class labels",
                _source_line(code, tick_match),
            )
        elif _HEATMAP_CALL.search(code) and not _HEATMAP_LABELS.search(code):
            match = _HEATMAP_CALL.search(code)
            add(
                "FIGURE_CONFUSION_AXIS_CONTINUOUS",
                "confusion matrix heatmap has no class tick labels; the axes "
                "must carry the class labels, not row/column indices",
                _source_line(code, match) if match else "",
            )

    legend_match = _LEGEND_RAW_FORMAT.search(code)
    if legend_match and legend_match.group(1) not in (None, "2", "3"):
        add(
            "FIGURE_LEGEND_NUMBER_FORMAT",
            "legend numbers are printed with a raw fixed format; format them by "
            "the quantity's type (2-3 decimals, no leading zero for bounded stats)",
            _source_line(code, legend_match),
            severity="minor",
        )
    return findings


def figure_source_findings(output_dir: str) -> list[dict[str, Any]]:
    """Scan the generated analysis code when the run kept it."""
    for name in _SOURCE_CANDIDATES:
        text = _read_text(os.path.join(output_dir, name))
        if text:
            return scan_figure_source(text)
    return []


# ---------------------------------------------------------------------------
# Figure / caption / prose reconciliation
# ---------------------------------------------------------------------------


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text or "")
    return [part.strip() for part in parts if part and part.strip()]


def _figure_environments(paper_tex: str) -> list[dict[str, str]]:
    envs: list[dict[str, str]] = []
    for match in _FIGURE_ENV.finditer(paper_tex or ""):
        body = match.group(1)
        graphics = _INCLUDEGRAPHICS.search(body)
        if not graphics:
            continue
        caption_match = _CAPTION.search(body)
        label_match = _LABEL.search(body)
        envs.append(
            {
                "file": os.path.basename(graphics.group(1).strip()),
                "caption": caption_match.group(1).strip() if caption_match else "",
                "label": label_match.group(1).strip() if label_match else "",
            }
        )
    return envs


def _clean_latex_sentence(text: str) -> str:
    """Drop figure-environment scaffolding that a sentence split leaves in."""
    cleaned = re.sub(r"\\label\{[^}]*\}", " ", text)
    cleaned = re.sub(r"\\end\{figure\*?\}", " ", cleaned)
    cleaned = re.sub(r"\\begin\{figure\*?\}", " ", cleaned)
    cleaned = re.sub(r"\\centering|\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _prose_for_label(paper_tex: str, label: str) -> list[str]:
    """Sentences that reference the figure, plus the following sentence.

    The F11 defect sentence ("The departure ... is largest ... in the
    low-probability bins") follows the sentence that carries the figure
    cross-reference. A check that only reads the referencing sentence sees
    the container and never the claim.
    """
    if not label:
        return []
    sentences = _sentences(paper_tex or "")
    collected: list[str] = []
    for index, sentence in enumerate(sentences):
        if label not in sentence:
            continue
        collected.append(_clean_latex_sentence(sentence))
        if index + 1 < len(sentences):
            following = _clean_latex_sentence(sentences[index + 1])
            if following and "\\ref{fig:" not in following and "\\subsection" not in following:
                collected.append(following)
    return [chunk for chunk in collected if chunk]


def _captions_by_file(paper_tex: str) -> dict[str, list[str]]:
    """All caption/paragraph text attached to each embedded figure file."""
    paper_tex = paper_tex or ""
    by_file: dict[str, list[str]] = {}
    envs = _figure_environments(paper_tex)
    for env in envs:
        chunks = by_file.setdefault(env["file"], [])
        if env["caption"]:
            chunks.append(env["caption"])
        chunks.extend(_prose_for_label(paper_tex, env["label"]))
    return by_file


_COMBINED_ROC_PR = re.compile(
    r"(?:receiver operating characteristic|\broc\b)[^.]{0,80}"
    r"(?:precision[\s\u2013-]+recall|\bpr\b)",
    re.IGNORECASE,
)


def _estimand_keywords_in(text: str) -> set[str]:
    found: set[str] = set()
    lowered = text or ""
    # A two-panel ROC + precision-recall figure legitimately names both panels;
    # report the combined estimand once instead of each panel as a "wrong" one.
    if _COMBINED_ROC_PR.search(lowered) and re.search(r"\broc\b|receiver operating", lowered, re.IGNORECASE):
        if re.search(r"precision[\s\u2013-]+recall", lowered, re.IGNORECASE):
            return {"roc_pr_curves"}
    for estimand, patterns in _ESTIMAND_KEYWORDS.items():
        for pattern in patterns:
            if re.search(pattern, lowered, re.IGNORECASE):
                found.add(estimand)
                break
    return found


def _value_zone(index: int, count: int) -> str:
    if count <= 1:
        return "middle"
    position = index / (count - 1)
    if position >= 0.75:
        return "high"
    if position <= 0.25:
        return "low"
    return "middle"


def _calibration_bins(sidecar: dict[str, Any]) -> list[dict[str, float]]:
    values = sidecar.get("values")
    rows: list[dict[str, float]] = []
    if not isinstance(values, list):
        return rows
    for row in values:
        if not isinstance(row, dict):
            continue
        predicted = _num(row.get("predicted", row.get("mean_predicted")))
        observed = _num(row.get("observed", row.get("fraction_positive")))
        n = _num(row.get("n"))
        if predicted is None or observed is None:
            continue
        rows.append({"predicted": predicted, "observed": observed, "n": n or 0.0})
    rows.sort(key=lambda item: item["predicted"])
    return rows


def _snippet(text: str, token: str, width: int = 240) -> str:
    index = text.find(token)
    if index < 0:
        return text[:width].strip()
    start = max(0, index - width // 2)
    return text[start:start + width].strip()


def _finding(
    *,
    figure: str,
    kind: str,
    severity: str,
    message: str,
    snippet: str,
    caption: str = "",
) -> dict[str, Any]:
    return {
        "code": FIGURE_MISMATCH_CODE,
        "severity": severity,
        "kind": kind,
        "message": message,
        "snippet": snippet,
        "caption": caption,
        "figure": figure,
        "artifact": sidecar_filename(figure),
    }


def reconcile_figures(
    sidecars: Iterable[dict[str, Any]],
    paper_tex: str,
    results: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """The deterministic figure contract check (F10/F11).

    For every embedded figure: the model, estimand, binning and plotted values
    recorded in its sidecar are held against its caption and the prose that
    references it. When the sidecar records nothing, a caption or sentence
    that still attributes the figure to 'the best model' or to a named model,
    or that states a binning/trend, is itself a mismatch: the Writer was told
    not to make claims the artifacts cannot back.
    """
    results = results if isinstance(results, dict) else {}
    by_file = {
        os.path.basename(str(sidecar.get("file") or "")): sidecar
        for sidecar in sidecars
        if isinstance(sidecar, dict)
    }
    known_models = sorted(
        {
            str(name)
            for name in (results.get("all_models") or {})
            if isinstance(name, str)
        }
        | {
            str(results[key])
            for key in ("best_model", "best_single_model", "shap_model")
            if isinstance(results.get(key), str)
        }
    )
    best_model = results.get("best_model") if isinstance(results.get("best_model"), str) else None
    captions = _captions_by_file(paper_tex)
    findings: list[dict[str, Any]] = []

    for filename, texts in sorted(captions.items()):
        sidecar = by_file.get(filename)
        if sidecar is None:
            continue
        caption = texts[0] if texts else ""
        # Model/binning/trend claims are checked against the caption AND the
        # label-referencing prose (F10's defect sentence lived in the prose).
        # The estimand comparison below uses the CAPTION only: the old code
        # joined in the sentence AFTER a figure reference, which often
        # introduces a DIFFERENT figure, so a calibration figure was reported
        # as "caption describes confusion_matrix" purely because the next
        # sentence introduced the confusion matrix.
        joined = " ".join(texts)
        model = sidecar.get("model")
        recorded = bool(sidecar.get("recorded")) or sidecar.get("source") == "recorded_sidecar"

        # -- model agreement (F10) --------------------------------------
        mentioned = find_model_mentions(joined, known_models)
        if isinstance(model, str) and model.strip():
            wrong = [name for name in mentioned if not model_equivalent(name, model)]
            if wrong:
                findings.append(
                    _finding(
                        figure=filename,
                        kind="model",
                        severity="critical",
                        message=(
                            f"{filename} plots {model}, but its caption/text names "
                            f"{', '.join(wrong)}"
                        ),
                        snippet=_snippet(joined, wrong[0]),
                        caption=caption,
                    )
                )
            best_hits = _BEST_MODEL_PHRASE.findall(joined)
            if best_hits:
                if best_model and not model_equivalent(model, best_model):
                    findings.append(
                        _finding(
                            figure=filename,
                            kind="model",
                            severity="critical",
                            message=(
                                f"{filename} plots {model}, but its caption/text calls it "
                                f"the best model; results.best_model is {best_model}"
                            ),
                            snippet=_snippet(joined, best_hits[0]),
                            caption=caption,
                        )
                    )
                else:
                    findings.append(
                        _finding(
                            figure=filename,
                            kind="model",
                            severity="major",
                            message=(
                                f"{filename}: caption/text says 'the best model' without "
                                f"naming it; write 'the {model} (best model)'"
                            ),
                            snippet=_snippet(joined, best_hits[0]),
                            caption=caption,
                        )
                    )
        else:
            if mentioned:
                findings.append(
                    _finding(
                        figure=filename,
                        kind="metadata_missing",
                        severity="major",
                        message=(
                            f"{filename} has no recorded model, but its caption/text "
                            f"names {', '.join(mentioned)}; the Analyst metadata is absent, "
                            "so no model-specific claim can be made"
                        ),
                        snippet=_snippet(joined, mentioned[0]),
                        caption=caption,
                    )
                )
            best_hits = _BEST_MODEL_PHRASE.findall(joined)
            if best_hits:
                findings.append(
                    _finding(
                        figure=filename,
                        kind="metadata_missing",
                        severity="major",
                        message=(
                            f"{filename} has no recorded model, but its caption/text calls "
                            "it the best model; name the model only from the figure metadata"
                        ),
                        snippet=_snippet(joined, best_hits[0]),
                        caption=caption,
                    )
                )

        # -- estimand agreement (F10/F11) -------------------------------
        recorded_estimand = _normalize_estimand(sidecar.get("estimand"), filename)
        if recorded:
            in_text = _estimand_keywords_in(caption)
            wrong_estimands = sorted(
                item
                for item in in_text
                if item != recorded_estimand and recorded_estimand != "other"
            )
            if wrong_estimands:
                findings.append(
                    _finding(
                        figure=filename,
                        kind="estimand",
                        severity="critical",
                        message=(
                            f"{filename} records estimand {recorded_estimand!r}, but its "
                            f"caption/text describes {', '.join(wrong_estimands)}"
                        ),
                        snippet=_snippet(joined, wrong_estimands[0]),
                        caption=caption,
                    )
                )

        # -- binning agreement (F11) -----------------------------------
        claim_scheme: Optional[str] = None
        if _DECILE_WORD.search(joined) or _EQUAL_FREQ_WORD.search(joined):
            claim_scheme = "equal_frequency"
        elif _EQUAL_WIDTH_WORD.search(joined):
            claim_scheme = "equal_width"
        binning = sidecar.get("binning") if isinstance(sidecar.get("binning"), dict) else None
        recorded_scheme = str(binning.get("scheme")) if binning else ""
        if claim_scheme:
            if recorded and recorded_scheme and recorded_scheme not in ("none", claim_scheme):
                findings.append(
                    _finding(
                        figure=filename,
                        kind="binning",
                        severity="critical",
                        message=(
                            f"{filename}: caption/text says {claim_scheme}, but the figure "
                            f"metadata records {recorded_scheme} binning"
                        ),
                        snippet=_snippet(
                            joined,
                            "decile" if claim_scheme == "equal_frequency" else "equal-width",
                        ),
                        caption=caption,
                    )
                )
            elif not (binning and recorded_scheme not in ("", "none")):
                findings.append(
                    _finding(
                        figure=filename,
                        kind="metadata_missing",
                        severity="major",
                        message=(
                            f"{filename}: caption/text states a binning scheme "
                            f"({claim_scheme}), but the figure metadata records none"
                        ),
                        snippet=_snippet(
                            joined,
                            "decile" if claim_scheme == "equal_frequency" else "equal-width",
                        ),
                        caption=caption,
                    )
                )
        bin_match = _BIN_COUNT.search(joined)
        if bin_match and binning and _num(binning.get("n_bins")):
            claimed = int(bin_match.group(1))
            actual = int(float(binning["n_bins"]))
            if claimed != actual:
                findings.append(
                    _finding(
                        figure=filename,
                        kind="binning",
                        severity="critical",
                        message=(
                            f"{filename}: caption/text says {claimed} bins, but the figure "
                            f"metadata records {actual}"
                        ),
                        snippet=_snippet(joined, bin_match.group(0)),
                        caption=caption,
                    )
                )

        # -- plotted values vs trend claims (F11) ----------------------
        bins = _calibration_bins(sidecar) if recorded_estimand == "calibration_curve" else []
        claim_zone: Optional[str] = None
        claim_match = _TREND_CLAIM.search(joined) or _TREND_CLAIM_REVERSED.search(joined)
        if claim_match:
            claim_zone = claim_match.group("where").lower()
        elif _TOP_BIN_CLAIM.search(joined) and re.search(
            r"largest|greatest|most", joined, re.IGNORECASE
        ):
            claim_zone = "high"
        if claim_zone:
            if bins:
                gaps = [abs(row["observed"] - row["predicted"]) for row in bins]
                index = max(range(len(gaps)), key=lambda i: gaps[i])
                actual_zone = _value_zone(index, len(gaps))
                if actual_zone != claim_zone:
                    findings.append(
                        _finding(
                            figure=filename,
                            kind="values",
                            severity="critical",
                            message=(
                                f"{filename}: caption/text says the departure is largest in "
                                f"the {claim_zone}-probability bins, but the plotted values "
                                f"put the largest gap in the {actual_zone} bins "
                                f"(predicted {bins[index]['predicted']:.2f}, observed "
                                f"{bins[index]['observed']:.2f})"
                            ),
                            snippet=_snippet(
                                joined, claim_match.group(0) if claim_match else "largest"
                            ),
                            caption=caption,
                        )
                    )
            else:
                findings.append(
                    _finding(
                        figure=filename,
                        kind="metadata_missing",
                        severity="major",
                        message=(
                            f"{filename}: caption/text makes a claim about where the "
                            "departure is largest, but the figure metadata records no "
                            "per-bin values to support it"
                        ),
                        snippet=_snippet(
                            joined, claim_match.group(0) if claim_match else "largest"
                        ),
                        caption=caption,
                    )
                )

    return _dedupe_findings(findings)


def _dedupe_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for finding in findings:
        key = (
            str(finding.get("figure")),
            str(finding.get("kind")),
            str(finding.get("message")),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(finding)
    unique.sort(key=lambda item: (str(item.get("figure")), str(item.get("kind"))))
    return unique


# ---------------------------------------------------------------------------
# The release hook
# ---------------------------------------------------------------------------


#: Title words that promise group-level quantities (means, percentages, n by
#: group).  A table whose columns are only standardized mean differences cannot
#: show them (the r2 x4college Table 1, "Baseline Characteristics by Treatment
#: Group", printed Covariate / Pre |SMD| / Post |SMD| only).
_GROUP_PROMISE_RE = re.compile(
    r"\b(?:baseline )?characteristics\b"
    r"|\b(?:means?|averages?)\b[^.]*\b(?:by|across)\b[^.]*\b(?:group|arm)s?\b",
    re.IGNORECASE,
)
_GROUP_COLUMN_RE = re.compile(
    r"\bmeans?\b|\baverages?\b|\bstandard deviations?\b|\bodd ratios?\b|\bpercent|\bproportion",
    re.IGNORECASE,
)


def table_title_row_mismatches(record: dict[str, Any]) -> list[str]:
    """Section 4.3: a table title must describe the rows the table prints.

    Pure read-only cross-check over one recorded table sidecar
    (tables/<id>.json: caption, header, column_kinds, rows).  A caption that
    promises group characteristics or means is refused when no printed column
    carries a group value (a mean, a percentage or an arm name); the title must
    describe the rows instead, e.g. "Standardized Mean Differences Before and
    After Matching" for a table that prints Covariate / Pre |SMD| / Post |SMD|.
    The caption text itself is produced by src/tables.py from the display spec
    (owner: names/tables workstream); this function is the cross-check only.
    """
    record = record if isinstance(record, dict) else {}
    title = re.sub(r"\s+", " ", str(record.get("caption") or "")).strip()
    if not title:
        return ["table has no caption"]
    if not _GROUP_PROMISE_RE.search(title):
        return []
    header = [str(item) for item in (record.get("header") or [])]
    group_columns = [item for item in header if _GROUP_COLUMN_RE.search(item)]
    if group_columns:
        return []
    return [
        "table caption promises group characteristics/means ("
        + title
        + ") but the printed columns are "
        + " / ".join(header)
        + " (no group value column)"
    ]


def figure_caption_mismatch_findings(
    run_dir: str,
    *,
    results: Optional[dict[str, Any]] = None,
    paper_tex: Optional[str] = None,
) -> list[dict[str, Any]]:
    """List-only alias for check_figure_contract()."""
    report = check_figure_contract(run_dir, results=results)
    if paper_tex is not None:
        output_dir = _output_dir(run_dir)
        loaded_results = (
            results
            if isinstance(results, dict)
            else (_read_json(os.path.join(output_dir, "results.json")) or {})
        )
        data_report = _read_json(os.path.join(output_dir, "data_report.json")) or {}
        sidecars = build_sidecars(output_dir, loaded_results, data_report)
        return reconcile_figures(sidecars, paper_tex, loaded_results)
    return list(report.get("findings") or [])


def check_figure_contract(
    run_dir: str,
    *,
    results: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Read-only figure contract check for the VERIFYING stage.

    Never writes, never compiles, never raises on missing artifacts. Returns
    'findings' (all code 'figure_caption_mismatch') for the release
    fail-closed signal, plus sidecars/validation for diagnostics.
    """
    report: dict[str, Any] = {
        "ok": True,
        "checked": False,
        "run_dir": str(run_dir),
        "sidecars": [],
        "findings": [],
        "validation": [],
        "counts": {"figures": 0, "with_metadata": 0, "mismatches": 0},
    }
    try:
        output_dir = _output_dir(run_dir)
        loaded = (
            results
            if isinstance(results, dict)
            else (_read_json(os.path.join(output_dir, "results.json")) or {})
        )
        data_report = _read_json(os.path.join(output_dir, "data_report.json")) or {}
        paper = _read_text(os.path.join(output_dir, "paper.tex.orig-latex"))
        if paper is None:
            paper = _read_text(os.path.join(output_dir, "paper.tex"))
        if paper is None:
            report["checked"] = False
            return report
        embedded = [env["file"] for env in _figure_environments(paper)]
        sidecars = build_sidecars(
            output_dir,
            loaded,
            data_report,
            figures=embedded or None,
        )
        if not sidecars:
            report["checked"] = True
            return report
        report["sidecars"] = sidecars
        findings = reconcile_figures(sidecars, paper, loaded)
        validation = validate_sidecars(sidecars, results=loaded, output_dir=output_dir)
        source_findings = figure_source_findings(output_dir)
        report["findings"] = findings
        report["validation"] = validation + [
            item for item in source_findings if item.get("code") != FIGURE_MISMATCH_CODE
        ]
        report["counts"] = {
            "figures": len(sidecars),
            "with_metadata": sum(1 for item in sidecars if item.get("recorded")),
            "mismatches": len(findings),
        }
        report["checked"] = True
        report["ok"] = not findings
        return report
    except Exception as exc:  # noqa: BLE001 - a hook must not take the stage down
        report["ok"] = False
        report["checked"] = False
        report["error"] = str(exc)
        return report
# ---------------------------------------------------------------------------
# Phase 1e: display plans (section 3.1) and APA captions (section 3.4)
# ---------------------------------------------------------------------------

#: task_type -> spec family. A spec family owns one canonical display plan.
_FAMILY_BY_TASK_TYPE: dict[str, str] = {
    "prediction": "prediction",
    "causal_soo": "causal",
    "causal_itr": "itr",
    "causal_did": "causal",
    "psychometrics": "psychometric",
    "psychometric": "psychometric",
}

FAMILIES: tuple[str, ...] = ("prediction", "causal", "itr", "psychometric")


def _entry(
    display_id: str,
    kind: str,
    family: str,
    title: str,
    *,
    order: int,
    stipend: str = "",
    helper: str = "",
    estimand: str = "",
    file: str = "",
    graphic: str = "",
    required: bool = True,
    main_text: bool = True,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": display_id,
        "kind": kind,
        "family": family,
        "title": title,
        "required": bool(required),
        "main_text": bool(main_text),
        "order": int(order),
        "stipend": stipend,
    }
    if kind == "figure":
        entry["graphic"] = graphic or (display_id + ".pdf")
        entry["sidecar"] = sidecar_filename(entry["graphic"])
        entry["helper"] = helper
        entry["estimand"] = estimand
        entry["note"] = ""
    else:
        entry["file"] = file or ("tables/" + display_id + ".tex")
        entry["note"] = stipend
    # Section 4.3 (H24a): the display's reader noun phrase comes from the
    # prose-owned registry (src.display_text), so the plan, the assembler and
    # the citation sentence cannot drift apart.
    module = _display_text_module()
    if module is not None:
        entry.setdefault(
            "citation", str(module.CITATION_BY_DISPLAY_ID.get(display_id, ""))
        )
    return entry


#: The section 3.1 display plan for every spec family. Ids are stable keys used
#: by the display plan, the figure sidecars and the Writer's
#: [[FIGURE:id]] / [[TABLE:id]] placeholders.
DEFAULT_DISPLAY_PLANS: dict[str, dict[str, list[dict[str, Any]]]] = {
    "prediction": {
        "main": [
            _entry("pred_tab1_sample", "table", "prediction",
                   "Sample and Outcome Rate",
                   order=1, stipend="Analytic sample, training and test splits, and the positive outcome rate."),
            _entry("pred_tab2_model_performance", "table", "prediction",
                   "Model Performance on the Held-Out Test Set",
                   order=2, stipend="AUC [95% CI], PR-AUC, Brier score, Brier skill score, calibration intercept and slope, and recall and precision at the stated threshold."),
            _entry("pred_tab3_increment", "table", "prediction",
                   "Nested-Model Increment in Discrimination",
                   order=3, stipend="Delta AUC [95% CI] for the added covariate block."),
            _entry("pred_tab4_subgroup", "table", "prediction",
                   "Subgroup Performance",
                   order=4, stipend="n, number of positive cases, and AUC [95% CI] by subgroup; not estimable where it applies."),
            _entry("pred_fig1_roc_pr", "figure", "prediction",
                   "ROC and Precision-Recall Curves",
                   order=5, helper="roc_pr_plot", estimand="roc_pr_curves"),
            _entry("pred_fig2_calibration", "figure", "prediction",
                   "Calibration of Predicted Probabilities",
                   order=6, helper="calibration_plot", estimand="calibration_curve"),
            _entry("pred_fig3_attribution", "figure", "prediction",
                   "Feature Attribution",
                   order=7, helper="attribution_plot", estimand="feature_importance"),
        ],
        "appendix": [
            _entry("pred_fig_a1_shap_beeswarm", "figure", "prediction",
                   "SHAP Value Distribution by Feature",
                   order=101, helper="attribution_beeswarm_plot", estimand="feature_importance",
                   required=False, main_text=False),
            _entry("pred_tab_a1_calibration_bins", "table", "prediction",
                   "Calibration Bins and Confidence Intervals",
                   order=102, stipend="Per-bin predicted risk, observed rate, n and 95% CI.",
                   required=False, main_text=False),
        ],
    },
    "causal": {
        "main": [
            _entry("cau_tab1_balance", "table", "causal",
                   "Baseline Characteristics by Treatment Group",
                   order=1, stipend="Covariate means or proportions by group and standardized mean differences before and after adjustment."),
            _entry("cau_tab2_estimates", "table", "causal",
                   "Effect Estimates by Estimator",
                   order=2, stipend="Point estimate, standard error, 95% CI, n and method for every estimator."),
            _entry("cau_fig1_forest", "figure", "causal",
                   "Forest Plot of Effect Estimates",
                   order=3, helper="forest_plot", estimand="average_treatment_effect"),
            _entry("cau_fig2_love", "figure", "causal",
                   "Standardized Mean Differences Before and After Adjustment",
                   order=4, helper="love_plot", estimand="standardized_mean_difference"),
            _entry("cau_fig3_overlap", "figure", "causal",
                   "Propensity Score Overlap Before and After Trimming",
                   order=5, helper="overlap_plot", estimand="propensity_score"),
        ],
        "appendix": [
            _entry("cau_fig_a1_love_full", "figure", "causal",
                   "All Standardized Mean Differences Before and After Adjustment",
                   order=101, helper="love_plot", estimand="standardized_mean_difference",
                   required=False, main_text=False),
        ],
    },
    "itr": {
        "main": [
            _entry("itr_tab1_sample", "table", "itr",
                   "Sample and Evaluation Split",
                   order=1, stipend="Analytic sample, training and evaluation splits, and the outcome rate."),
            _entry("itr_tab2_policy_values", "table", "itr",
                   "Policy Values and Value Gain",
                   order=2, stipend="Policy value with 95% CI for the learned rule, treat all, treat none and the best constant rule, and the value gain with its CI."),
            _entry("itr_tab3_subgroups", "table", "itr",
                   "Subgroup Policy Values",
                   order=3, stipend="Policy value in each subgroup with n and 95% CI."),
            _entry("itr_fig1_policy_values", "figure", "itr",
                   "Estimated Policy Values With Confidence Intervals",
                   order=4, helper="policy_values_plot", estimand="policy_value"),
            _entry("itr_fig2_policy_tree", "figure", "itr",
                   "Learned Treatment Rule",
                   order=5, helper="policy_tree_plot", estimand="policy_rule"),
        ],
        "appendix": [],
    },
    "psychometric": {
        "main": [
            _entry("psy_tab1_items", "table", "psychometric",
                   "Item Descriptions and Response Distributions",
                   order=1, stipend="Short item label, response distribution (%), mean, SD and percent missing."),
            _entry("psy_tab2_fit", "table", "psychometric",
                   "Model Fit Statistics",
                   order=2, stipend="Chi-square, df, CFI, TLI, RMSEA [95% CI] and SRMR for every model fitted."),
            _entry("psy_tab3_loadings", "table", "psychometric",
                   "Standardized Loadings and Reliability",
                   order=3, stipend="Standardized loadings with SE, and alpha and omega reliability with CIs."),
            _entry("psy_tab4_dif", "table", "psychometric",
                   "Differential Item Functioning by Item",
                   order=4, stipend="DIF effect size with flag for every item and grouping variable."),
            _entry("psy_fig1_information", "figure", "psychometric",
                   "Test Information and Conditional Standard Error",
                   order=5, helper="psychometric_info_plot", estimand="test_information"),
            _entry("psy_fig2_dif", "figure", "psychometric",
                   "DIF Effect Sizes Against Flagging Thresholds",
                   order=6, helper="dif_dotplot", estimand="dif_effect_size"),
        ],
        "appendix": [
            _entry("psy_fig_a1_loadings", "figure", "psychometric",
                   "Standardized Loadings With Confidence Intervals",
                   order=102, helper="loadings_dotplot", estimand="standardized_loading",
                   required=False, main_text=False),
            _entry("psy_fig_a2_information_by_group", "figure", "psychometric",
                   "Test Information by Group",
                   order=103, helper="psychometric_info_plot", estimand="test_information",
                   required=False, main_text=False),
            _entry("psy_fig1_information", "figure", "psychometric",
                   "Test Information and Conditional Standard Error",
                   order=104, helper="psychometric_info_plot", estimand="test_information",
                   required=False, main_text=False),
        ],
    },
}

#: The exact required_displays block a locked spec carries; the Lead inserts it
#: into runs/fixtures/spec_*.json. The two psychometric specs share the family
#: block except that the invariance spec also carries the primary
#: invariance-ladder table, which is its key-result display.
REQUIRED_DISPLAYS_BY_SPEC: dict[str, list[dict[str, Any]]] = {
    "paired_prediction_dropout_v1": DEFAULT_DISPLAY_PLANS["prediction"]["main"],
    "x1mtheff_x4college": DEFAULT_DISPLAY_PLANS["causal"]["main"],
    "x1mtheff_itr": DEFAULT_DISPLAY_PLANS["itr"]["main"],
    "psy_els_mathse_calibration": DEFAULT_DISPLAY_PLANS["psychometric"]["main"],
    "psy_hsls_matheff_invariance": [
        _entry("psy_tab0_invariance", "table", "psychometric",
               "Measurement Invariance Tests by Grouping Variable",
               order=1, stipend="Delta chi-square, Delta CFI, Delta RMSEA and the invariance decision at every ladder step for every grouping variable."),
        _entry("psy_tab2_fit", "table", "psychometric",
               "Model Fit Statistics",
               order=2, stipend="Chi-square, df, CFI, TLI, RMSEA [95% CI] and SRMR for every model fitted."),
        _entry("psy_tab3_loadings", "table", "psychometric",
               "Standardized Loadings and Reliability",
               order=3, stipend="Standardized loadings with SE, and alpha and omega reliability with CIs."),
        _entry("psy_tab4_dif", "table", "psychometric",
               "Differential Item Functioning by Item",
               order=4, stipend="DIF effect size with flag for every item and grouping variable."),
        _entry("psy_tab1_items", "table", "psychometric",
               "Item Descriptions and Response Distributions",
               order=5, stipend="Short item label, response distribution (%), mean, SD and percent missing."),
        _entry("psy_fig1_loadings", "figure", "psychometric",
               "Standardized Loadings With Confidence Intervals",
               order=6, helper="loadings_dotplot", estimand="standardized_loading"),
        _entry("psy_fig2_dif", "figure", "psychometric",
               "DIF Effect Sizes Against Flagging Thresholds",
               order=7, helper="dif_dotplot", estimand="dif_effect_size"),
    ],
}
#: family -> every figure display id its plan can require (main + appendix).
#: Used by the Analyst contract block to print the figure label contract.
FAMILY_FIGURE_IDS: dict[str, tuple[str, ...]] = {
    family: tuple(
        entry["id"]
        for section in ("main", "appendix")
        for entry in plan.get(section, [])
        if str(entry.get("kind")) == "figure"
    )
    for family, plan in DEFAULT_DISPLAY_PLANS.items()
}
#: The invariance spec adds psy_fig1_loadings to the psychometric family.
FAMILY_FIGURE_IDS["psychometric"] = tuple(
    dict.fromkeys(
        tuple(FAMILY_FIGURE_IDS.get("psychometric", ())) + ("psy_fig1_loadings",)
    )
)

# ---------------------------------------------------------------------------
# Phase 1f section 4.1: the display producer registry
# ---------------------------------------------------------------------------
#: Every display id a display plan can require maps to exactly one producer:
#: a certified plotting helper in src/plot_helpers.py (figures) or a table
#: builder in src/tables.py (tables), plus the result.json keys/arrays that
#: producer consumes. The registry is consulted at spec lock (a required
#: display with no registered producer, or one whose arrays are absent from
#: ANALYST_DISPLAY_DATA_CONTRACT, fails the lock) and after ANALYZING (the
#: host-side fallback builds a missing display whose arrays are recorded; one
#: classified retry asks the Analyst for the ones whose arrays are not).
#:
#: The requires field lists result paths: alternatives separated by "|", all
#: entries required; a "*" segment matches any mapping key.
DISPLAY_PRODUCER_REGISTRY: dict[str, dict[str, Any]] = {
    # ----- prediction (spec_paired_prediction_dropout_v1) -----
    "pred_tab1_sample": {
        "kind": "table", "family": "prediction", "module": "tables",
        "producer": "_build_sample_table",
        "requires": ["data_report.analytic_n|results.analytic_n"],
        "citation": "the analytic sample and the outcome rate",
    },
    "pred_tab2_model_performance": {
        "kind": "table", "family": "prediction", "module": "tables",
        "producer": "_build_prediction_performance",
        "requires": ["results.all_models", "results.calibration"],
        "citation": "model performance on the held-out test set",
    },
    "pred_tab3_increment": {
        "kind": "table", "family": "prediction", "module": "tables",
        "producer": "_build_increment",
        "requires": ["results.incremental_validity"],
        "citation": "the nested-model increment in discrimination",
    },
    "pred_tab4_subgroup": {
        "kind": "table", "family": "prediction", "module": "tables",
        "producer": "_build_subgroup",
        "requires": ["results.subgroup_performance"],
        "citation": "subgroup performance on the held-out test set",
    },
    "pred_fig1_roc_pr": {
        "kind": "figure", "family": "prediction", "module": "plot_helpers",
        "producer": "roc_pr_plot",
        "requires": ["results.roc_curves|results.test_predictions"],
        "citation": "receiver operating characteristic and precision-recall curves by model",
    },
    "pred_fig2_calibration": {
        "kind": "figure", "family": "prediction", "module": "plot_helpers",
        "producer": "calibration_plot",
        "requires": ["results.calibration.bins|results.test_predictions"],
        "citation": "calibration of the predicted probabilities",
    },
    "pred_fig3_attribution": {
        "kind": "figure", "family": "prediction", "module": "plot_helpers",
        "producer": "attribution_plot",
        "requires": ["results.top_features"],
        "citation": "feature attributions as mean absolute SHAP values",
    },
    # ----- causal (spec_x1mtheff_x4college) -----
    "cau_tab1_balance": {
        "kind": "table", "family": "causal", "module": "tables",
        "producer": "_build_balance",
        "requires": [
            "results.balance_diagnostics.*.pre_adjustment_smd|results.balance_table",
            "results.balance_diagnostics.*.post_adjustment_smd|results.balance_table",
        ],
        "citation": "baseline characteristics by treatment group and the standardized mean differences",
    },
    "cau_tab2_estimates": {
        "kind": "table", "family": "causal", "module": "tables",
        "producer": "_build_estimates",
        "requires": ["results.estimates"],
        "citation": "effect estimates by estimator",
    },
    "cau_fig1_forest": {
        "kind": "figure", "family": "causal", "module": "plot_helpers",
        "producer": "forest_plot",
        "requires": ["results.estimates"],
        "citation": "effect estimates with confidence intervals by estimator",
    },
    "cau_fig2_love": {
        "kind": "figure", "family": "causal", "module": "plot_helpers",
        "producer": "love_plot",
        "requires": [
            "results.balance_diagnostics.*.pre_adjustment_smd|results.balance_table",
            "results.balance_diagnostics.*.post_adjustment_smd|results.balance_table",
        ],
        "citation": "standardized mean differences before and after adjustment",
    },
    "cau_fig3_overlap": {
        "kind": "figure", "family": "causal", "module": "plot_helpers",
        "producer": "overlap_plot",
        "requires": ["results.propensity_scores", "results.positivity_diagnostics.trim_thresholds|results.propensity_scores"],
        "citation": "the distribution of estimated propensity scores by group",
    },
    "cau_fig_a1_love_full": {
        "kind": "figure", "family": "causal", "module": "plot_helpers",
        "producer": "love_plot",
        "requires": [
            "results.balance_diagnostics.*.pre_adjustment_smd|results.balance_table",
            "results.balance_diagnostics.*.post_adjustment_smd|results.balance_table",
        ],
        "citation": "all standardized mean differences before and after adjustment",
        "appendix": True,
    },
    # ----- ITR (spec_x1mtheff_itr) -----
    "itr_tab1_sample": {
        "kind": "table", "family": "itr", "module": "tables",
        "producer": "_build_sample_table",
        "requires": ["data_report.analytic_n|results.analytic_n"],
        "citation": "the sample and the evaluation split",
    },
    "itr_tab2_policy_values": {
        "kind": "table", "family": "itr", "module": "tables",
        "producer": "_build_policy_values",
        "requires": ["results.estimates.M7"],
        "citation": "the estimated college-attendance probabilities for the assignment rules",
    },
    "itr_tab3_subgroups": {
        "kind": "table", "family": "itr", "module": "tables",
        "producer": "_build_subgroup_values",
        "requires": ["results.estimates.M7.subgroup_value_parity"],
        "citation": "the estimated college-attendance probability in each subgroup",
    },
    "itr_fig1_policy_values": {
        "kind": "figure", "family": "itr", "module": "plot_helpers",
        "producer": "policy_values_plot",
        "requires": ["results.estimates.M7"],
        "citation": "the estimated college-attendance probabilities for the assignment rules",
    },
    "itr_fig2_policy_tree": {
        "kind": "figure", "family": "itr", "module": "plot_helpers",
        "producer": "policy_tree_plot",
        "requires": ["results.estimates.M6.policy_rule_text"],
        "citation": "the learned treatment rule",
    },
    # ----- psychometrics, calibration family (els_2002) -----
    "psy_tab1_items": {
        "kind": "table", "family": "psychometric", "module": "tables",
        "producer": "_build_items",
        # I35: the Analyst may record the CTT statistics flat
        # (P1_ctt.items) or per factor (P1_ctt.<factor>.items).  The contract
        # names the container; tables._build_items resolves either shape, so a
        # per-factor record is host-buildable and no Analyst retry is issued.
        "requires": ["measurement_results.P1_ctt.items|measurement_results.P1_ctt.*.items"],
        "citation": "the item descriptions and response distributions",
    },
    "psy_tab2_fit": {
        "kind": "table", "family": "psychometric", "module": "tables",
        "producer": "_build_fit",
        # tables._build_fit scans every measurement_results.<block>.fit dict;
        # the wildcard is the supported path mechanism.  Round-2 regression: the
        # old descriptive placeholder "<fit blocks>" was never resolvable, and
        # the new missing-reason text turned that into a false
        # required_display_missing.  A guard test keeps "<"/">" out of every
        # registered requires path.
        "requires": ["measurement_results.*.fit"],
        "citation": "model fit statistics",
    },
    "psy_tab3_loadings": {
        "kind": "table", "family": "psychometric", "module": "tables",
        "producer": "_build_loadings",
        "requires": ["measurement_results.P3_cfa.loadings"],
        "citation": "the standardized loadings and reliability",
    },
    "psy_tab4_dif": {
        "kind": "table", "family": "psychometric", "module": "tables",
        "producer": "_build_dif",
        "requires": ["measurement_results.P5_dif"],
        "citation": "the differential item functioning results by item",
    },
    "psy_fig1_information": {
        "kind": "figure", "family": "psychometric", "module": "plot_helpers",
        "producer": "psychometric_info_plot",
        "requires": ["measurement_results.P4_grm.theta_grid", "measurement_results.P4_grm.test_information"],
        "citation": "test information and conditional standard error across the latent trait",
    },
    "psy_fig2_dif": {
        "kind": "figure", "family": "psychometric", "module": "plot_helpers",
        "producer": "dif_dotplot",
        "requires": ["measurement_results.P5_dif"],
        "citation": "DIF effect sizes against the flagging thresholds",
    },
    "psy_fig_a1_loadings": {
        "kind": "figure", "family": "psychometric", "module": "plot_helpers",
        "producer": "loadings_dotplot",
        "requires": ["measurement_results.P3_cfa.loadings"],
        "citation": "standardized loadings with confidence intervals",
        "appendix": True,
    },
    "psy_fig_a2_information_by_group": {
        "kind": "figure", "family": "psychometric", "module": "plot_helpers",
        "producer": "psychometric_info_plot",
        "requires": ["measurement_results.P4_grm.theta_grid", "measurement_results.P4_grm.test_information"],
        "citation": "test information by group",
        "appendix": True,
    },
    # ----- psychometrics, invariance family (hsls09) -----
    "psy_tab0_invariance": {
        "kind": "table", "family": "psychometric", "module": "tables",
        "producer": "_build_invariance",
        "requires": ["measurement_results.P6_invariance"],
        "citation": "the measurement invariance tests by grouping variable",
    },
    "psy_fig1_loadings": {
        "kind": "figure", "family": "psychometric", "module": "plot_helpers",
        "producer": "loadings_dotplot",
        "requires": ["measurement_results.P3_cfa.loadings"],
        "citation": "standardized loadings with confidence intervals",
    },
}

#: Section 3/4.2 (H20): every FIGURE in the producer registry declares where
#: its reader-facing labels come from.  A helper must never meet a raw code like
#: S1MENJOYING: the Analyst contract block names the registry map, the host-side
#: fallback resolves it with src.tables.variable_label_map, and the tests assert
#: every figure entry has a label contract.
FIGURE_LABEL_CONTRACT: dict[str, dict[str, str]] = {
    "pred_fig1_roc_pr": {
        "model": "plot_helpers.display_model_name",
        "auc": "results.all_models.<model>.auc",
        "n": "data_report.n_test|results.calibration.n",
    },
    "pred_fig2_calibration": {
        "model": "plot_helpers.display_model_name",
        "outcome": "data_report.outcome_variable",
        "n": "results.calibration.n|data_report.n_test",
    },
    "pred_fig3_attribution": {
        "feature": "registry.variables.<name>.label",
        "model": "plot_helpers.display_model_name",
        "n": "data_report.n_test",
    },
    "cau_fig1_forest": {
        "row": "results.estimates.<id>.method_name|tables._METHOD_LABELS",
    },
    "cau_fig2_love": {
        "variable": "registry.variables.<name>.label",
        "level": "registry category label|results.balance_table.level",
    },
    "cau_fig3_overlap": {
        "group": "reader words: treated / comparison students",
    },
    "cau_fig_a1_love_full": {
        "variable": "registry.variables.<name>.label",
        "level": "registry category label|results.balance_table.level",
    },
    "itr_fig1_policy_values": {
        "row": "producer row labels (learned rule, treat all, treat none, best constant)",
        "model": "tables._METHOD_LABELS",
        "n": "results.estimates.M7.n|data_report.analytic_n",
    },
    "itr_fig2_policy_tree": {
        "feature": "registry.variables.<name>.label",
        "model": "tables._METHOD_LABELS",
        "n": "data_report.analytic_n",
    },
    "psy_fig1_information": {
        "curve": "results.scale_name|reader words",
        "model": "tables._MODEL_LABELS",
    },
    "psy_fig2_dif": {
        "item": "registry.item_banks.<bank>.item_labels",
        "group": "registry.variables.<name>.label",
        "model": "tables._MODEL_LABELS",
    },
    "psy_fig_a2_information_by_group": {
        "curve": "registry group labels",
        "model": "tables._MODEL_LABELS",
    },
    "psy_fig1_loadings": {
        "item": "registry.item_banks.<bank>.item_labels",
        "model": "tables._MODEL_LABELS",
    },
    "psy_fig_a1_loadings": {
        "item": "registry.item_banks.<bank>.item_labels",
        "model": "tables._MODEL_LABELS",
    },
}


def figure_label_contract(display_id: Any) -> dict[str, str]:
    """The declared label sources for one figure display (empty when none)."""
    return dict(FIGURE_LABEL_CONTRACT.get(str(display_id or ""), {}))


def figure_label_contract_errors() -> list[str]:
    """Every figure in the producer registry must declare its label sources."""
    errors: list[str] = []
    for display_id, entry in DISPLAY_PRODUCER_REGISTRY.items():
        if str(entry.get("kind")) != "figure":
            continue
        contract = figure_label_contract(display_id)
        if not contract:
            errors.append(f"figure {display_id!r} has no registry label contract")
    for display_id in FIGURE_LABEL_CONTRACT:
        entry = DISPLAY_PRODUCER_REGISTRY.get(display_id)
        if entry is None or str(entry.get("kind")) != "figure":
            errors.append(f"label contract names unknown figure display {display_id!r}")
    return errors


#: H8's missing-display ids, mapped to the spec display ids that produce them.
#: The 1e run recorded legacy ids for the same quantities; the one-route rule
#: quarantines those legacy artifacts, so the registry documents the mapping
#: the report uses and the producer test asserts each canonical id is covered.
LEGACY_DISPLAY_ALIASES: dict[str, str] = {
    "model_comparison": "pred_tab2_model_performance",
    "subgroup_performance": "pred_tab4_subgroup",
    "feature_importance": "pred_fig3_attribution",
    "roc_curves": "pred_fig1_roc_pr",
    "calibration_curve": "pred_fig2_calibration",
    "invariance_table": "psy_tab0_invariance",
}

#: The Analyst's display data contract: the result.json keys/arrays a display
#: producer consumes, per spec family. A display whose producer requires a key
#: that is not declared here fails the spec lock: the Analyst would never
#: record it. The mapping is the machine-readable source of truth the Analyst
#: prompt block is generated from (analyst_display_contract_block).
ANALYST_DISPLAY_DATA_CONTRACT: dict[str, dict[str, str]] = {
    "prediction": {
        "results.test_predictions": "{y_true, models: {model: [score, ...]}, partition} for every model on the same held-out test rows; numbers, not figures (the round-1 single-model {y_true, y_prob, model} shape is still read by the old fallback)",
        "results.roc_curves": "model -> {fpr, tpr, auc, auc_ci_lower, auc_ci_upper, precision, recall, pr_auc} computed on the held-out test split",
        "results.calibration.bins": "equal-frequency deciles of predicted risk: [{predicted, observed, n, ci_lower, ci_upper}]",
        "results.calibration": "aggregate calibration metrics: calibration_intercept, calibration_slope, model, n, bin_edges",
        "results.all_models": "model -> performance row (AUC, PR-AUC, Brier, calibration, threshold metrics)",
        "results.best_model": "the display model key the text calls best/primary",
        "results.top_features": "[{feature, shap_mean_abs}] with registry labels, log-odds units",
        "results.incremental_validity": "nested-model delta AUC with its confidence interval",
        "results.subgroup_performance": "subgroup -> {n, positives, auc, auc_ci_lower, auc_ci_upper}",
        "data_report.analytic_n": "integer analytic sample size",
        "results.analytic_n": "integer analytic sample size",
        "data_report.n_train": "integer training-split size",
        "data_report.n_test": "integer held-out test-split size",
        "data_report.class_balance": "outcome counts and positive rate",
    },
    "causal": {
        "results.estimates": "estimator -> {point_estimate, ci_lower, ci_upper, se, n}",
        "results.balance_diagnostics.*.pre_adjustment_smd": "covariate -> signed SMD before adjustment (registry display labels)",
        "results.balance_diagnostics.*.post_adjustment_smd": "covariate -> signed SMD after adjustment",
        "results.balance_table": "alternative balance rows [{variable, level, smd_pre, smd_post}]",
        "results.propensity_scores": "{treated: [...], comparison: [...]} raw estimated propensity scores",
        "results.positivity_diagnostics.trim_thresholds": "[lower, upper] trimming bounds (or empty when no trimming happened)",
        "data_report.analytic_n": "integer analytic sample size",
        "results.analytic_n": "integer analytic sample size",
        "data_report.n_train": "integer training-split size",
        "data_report.n_test": "integer held-out test-split size",
        "data_report.class_balance": "outcome counts and positive rate",
    },
    "itr": {
        # The fix trial (2026-11-11): both lines name what the policy-value
        # helper returns. Until then the first said "value_gain and their CIs"
        # (the helper's key is value_gain_vs_best_constant; the analysis code
        # read "value_gain" in 9 of the 10 recorded treatment-rule runs, and
        # round 95's ho_itr run lost its interval to the KeyError) and the
        # second gave the rows as {value_difference, ci_lower, ci_upper, n},
        # a third shape beside the output schema's and the skill's.
        "results.estimates.M7": (
            "policy-value evaluation, under the keys "
            "analysis_helpers.itr_crossfit_policy_value returns: policy_value, "
            "value_treat_all, value_treat_none, value_gain_vs_best_constant, "
            "gain_ci_lower, gain_ci_upper, se_method, n_folds"
        ),
        "results.estimates.M7.subgroup_value_parity": (
            "variable -> level -> {policy_value, n, n_positive, ci_lower, ci_upper}: "
            "record the rows the same helper call hands over as "
            "result[\"subgroup_value_parity\"] (each policy_value is that level's "
            "own policy value on the scale of M7.policy_value, never a difference; a "
            "row has n_positive only for a 0/1 outcome and an interval only for a "
            "level in ten or more clusters; the scores behind the rows stay inside "
            "the helper, so do not compute them another way)"
        ),
        "results.estimates.M6.policy_rule_text": "sklearn export_text string for the fitted treatment rule",
        "data_report.analytic_n": "integer analytic sample size",
        "results.analytic_n": "integer analytic sample size",
        "data_report.n_train": "integer training-split size",
        "data_report.n_test": "integer held-out test-split size",
        "data_report.class_balance": "outcome counts and positive rate",
    },
    "psychometric": {
        # I35: the CTT statistics may be recorded flat (P1_ctt.items) or per
        # factor (P1_ctt.<factor>.items); both shapes are host-buildable.
        "measurement_results.P1_ctt.items": "flat item rows {item, mean, sd, missing_pct, response_distribution}",
        "measurement_results.P1_ctt.*.items": "per-factor item rows {item, mean, sd, missing_pct, response_distribution}",
        "measurement_results.P3_cfa.loadings": "item rows {item, est_std, se}",
        "measurement_results.P4_grm.theta_grid": "latent-trait grid",
        "measurement_results.P4_grm.test_information": "test information on theta_grid",
        "measurement_results.P5_dif": "grouping -> {items: [{item, delta_pseudo_r2, flagged, ci_lower, ci_upper}]}; short item text and registry grouping label",
        "measurement_results.P6_invariance": "grouping -> {steps: [{step, delta_chisq, delta_cfi, delta_rmsea, decision}]}",
        "measurement_results.*.fit": "any measurement_results.<block>.fit dict {chisq, df, cfi, tli, rmsea, srmr}; tables._build_fit scans every recorded block",
    },
}

_REGISTRY_PATH_SPLIT = re.compile(r"\.")
_WILDCARD = "*"
#: A descriptive placeholder in a registered requires path ("<fit blocks>"):
#: it names a class of recorded blocks, not a literal key.  It is treated as a
#: wildcard at its level; the table's own build predicate still decides whether
#: the recorded shape is usable (H12), so this cannot mark an unbuildable table
#: present.  Round-2 regression: psy_tab2_fit's placeholder path was reported
#: missing on a recorded cell whose fit blocks are recorded.
_PLACEHOLDER_SEGMENT = re.compile(r"^<.+>$")


def _registry_aliases(display_id: str) -> str:
    """Canonical spec display id for a legacy 1e display id (or itself)."""
    return LEGACY_DISPLAY_ALIASES.get(str(display_id), str(display_id))


def display_producer_registry() -> dict[str, dict[str, Any]]:
    """The producer registry, deep-copied so callers cannot mutate it."""
    import copy

    return copy.deepcopy(DISPLAY_PRODUCER_REGISTRY)


def display_producer(display_id: Any) -> Optional[dict[str, Any]]:
    """The registry entry for a display id (legacy aliases resolve)."""
    return DISPLAY_PRODUCER_REGISTRY.get(_registry_aliases(str(display_id or "")))


def _producer_callable(entry: dict[str, Any]) -> Any:
    """Resolve the registered producer function, or None when it is absent."""
    module = str(entry.get("module") or "")
    producer = str(entry.get("producer") or "")
    if not producer:
        return None
    try:
        if module == "plot_helpers":
            from . import plot_helpers as helpers
        elif module == "tables":
            from . import tables as helpers
        else:
            return None
        return getattr(helpers, producer, None)
    except Exception:  # noqa: BLE001 - an import failure is a registry error
        return None


def _contract_keys(family: str) -> dict[str, str]:
    return ANALYST_DISPLAY_DATA_CONTRACT.get(str(family or ""), {})


def _contract_has(family: str, path: str) -> bool:
    """True when a registry requirement is declared in the Analyst contract."""
    contract = _contract_keys(family)
    if not contract:
        return False
    for alternative in str(path).split("|"):
        candidate = alternative.strip()
        if not candidate:
            continue
        if candidate in contract:
            return True
        if _WILDCARD in candidate:
            prefix, _, suffix = candidate.partition(_WILDCARD)
            for key in contract:
                if key.startswith(prefix) and key.endswith(suffix):
                    return True
    return False


def display_registry_errors(spec: Optional[dict[str, Any]]) -> list[str]:
    """Spec-lock gate (PHASE1F section 4.1): every required display producer.

    Fails when a required display has no registered producer, when the
    producer is not a certified helper/table builder, when the producer needs
    arrays that are not in the Analyst display data contract, or when a plan
    entry's declared helper disagrees with the registry.
    """
    spec = spec if isinstance(spec, dict) else {}
    family = spec_family(spec)
    errors: list[str] = []
    if not family:
        errors.append("display registry: the spec declares no display family (task_type/display_family)")
        return errors
    try:
        use_default = not (isinstance(spec.get("required_displays"), list) and spec.get("required_displays"))
        entries = (
            [dict(item) for item in default_plan(family)["main"]]
            if use_default
            else required_displays_for(spec)
        )
    except (TypeError, ValueError) as exc:
        return ["display registry: the display plan is invalid: " + str(exc)]
    try:
        appendix = appendix_displays_for(spec)
    except (TypeError, ValueError):
        appendix = []
    # Only REQUIRED displays gate the lock. An optional appendix display whose
    # producer is not implemented (e.g. the SHAP beeswarm helper) never blocks
    # the spec; it is reported by validate_display_registry as a warning.
    optional = [dict(item) for item in appendix if not bool(item.get("required", True))]
    for entry in list(entries):
        display_id = str(entry.get("id") or "")
        registered = display_producer(display_id)
        if registered is None:
            errors.append(f"display registry: required display {display_id!r} has no registered producer")
            continue
        if str(registered.get("kind")) != str(entry.get("kind") or registered.get("kind")):
            errors.append(
                f"display registry: {display_id!r} is registered as a {registered.get('kind')} "
                f"but the plan declares a {entry.get('kind')}"
            )
        if str(registered.get("family")) != family:
            errors.append(
                f"display registry: {display_id!r} is registered for family "
                f"{registered.get('family')!r}, not {family!r}"
            )
        if _producer_callable(registered) is None:
            errors.append(
                f"display registry: {display_id!r} names producer "
                f"{registered.get('producer')!r} in {registered.get('module')!r}, which does not exist"
            )
        declared_helper = str(entry.get("helper") or "")
        if declared_helper and declared_helper != str(registered.get("producer")):
            errors.append(
                f"display registry: {display_id!r} declares helper {declared_helper!r} "
                f"but the registry producer is {registered.get('producer')!r}"
            )
        requires = [str(path) for path in (registered.get("requires") or [])]
        if not requires:
            errors.append(f"display registry: {display_id!r} declares no result arrays")
        for path in requires:
            if not _contract_has(family, path):
                errors.append(
                    f"display registry: {display_id!r} requires {path!r}, which is not in "
                    f"the Analyst display data contract for {family!r}"
                )
    return errors


def display_registry_warnings(spec: Optional[dict[str, Any]]) -> list[str]:
    """Optional appendix displays with no certified producer (non-blocking)."""
    spec = spec if isinstance(spec, dict) else {}
    family = spec_family(spec)
    if not family:
        return []
    try:
        appendix = appendix_displays_for(spec)
    except (TypeError, ValueError):
        return []
    warnings: list[str] = []
    for entry in appendix:
        if bool(entry.get("required", True)):
            continue
        display_id = str(entry.get("id") or "")
        if display_producer(display_id) is None:
            warnings.append(
                f"display registry: optional appendix display {display_id!r} has no "
                f"registered producer (declared helper {entry.get('helper')!r}); it is "
                "never required for release"
            )
    return warnings


def validate_display_registry(spec: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Machine-readable spec-lock result for the display producer registry."""
    errors = display_registry_errors(spec)
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": display_registry_warnings(spec),
        "family": spec_family(spec),
    }


def analyst_display_contract(family: str) -> dict[str, str]:
    """The machine-readable Analyst display data contract for a family."""
    return dict(_contract_keys(family))


def analyst_display_contract_block(family: str) -> str:
    """The contract block the Analyst prompt must carry (Lead wires it in).

    Generated from ANALYST_DISPLAY_DATA_CONTRACT so the prompt, the registry
    and the spec-lock gate cannot drift apart.
    """
    contract = analyst_display_contract(family)
    if not contract:
        return ""
    lines = [
        "",
        "## DISPLAY DATA CONTRACT (Phase 1f section 4.1)",
        "The registry names, for every required display, the certified helper or",
        "table builder that makes it and the result keys/arrays it needs. Record",
        "these arrays in results.json; a display whose arrays are missing gets one",
        "classified retry and then blocks the run.",
    ]
    for key in sorted(contract):
        lines.append("- " + key + ": " + contract[key])
    label_lines: list[str] = []
    for display_id in sorted(FAMILY_FIGURE_IDS.get(family, ())):
        label_contract = figure_label_contract(display_id)
        if not label_contract:
            continue
        rendered = "; ".join(
            f"{field} <- {source}" for field, source in sorted(label_contract.items())
        )
        label_lines.append("- " + display_id + ": " + rendered)
    if label_lines:
        lines.extend(
            [
                "",
                "Figure label contract (section 4.2): pass these registry labels to the",
                "helper, never a raw item/variable code or a model class name.",
            ]
        )
        lines.extend(label_lines)
    return chr(10).join(lines) + chr(10)


def _results_path_present(
    results: dict[str, Any],
    path: str,
    data_report: Optional[dict[str, Any]] = None,
) -> bool:
    """True when a dotted contract path exists and is not empty.

    Contract paths are written "results.<key>" or "data_report.<key>". The
    data_report artifact is produced by the DataEngineer before ANALYZING, so
    a data_report path is satisfied unless a data_report mapping was supplied
    and the key is absent from it (a display retry cannot create it).
    """
    source, _, rest = str(path).strip().partition(".")
    segments = [segment for segment in _REGISTRY_PATH_SPLIT.split(rest) if segment]
    if source == "data_report":
        if data_report is None:
            return True
        current: Any = data_report
    elif source == "results":
        current = results
    else:  # a path without a source prefix is a results path
        segments = [segment for segment in _REGISTRY_PATH_SPLIT.split(str(path).strip()) if segment]
        current = results
    segments = [_WILDCARD if _PLACEHOLDER_SEGMENT.match(segment) else segment for segment in segments]
    return _path_in(current, segments)


def _path_in(current: Any, segments: list[str]) -> bool:
    """Walk dotted segments; a wildcard matches any mapping key at its level."""
    if not segments:
        return current not in (None, "", [], {})
    part = segments[0]
    if part == _WILDCARD:
        if not isinstance(current, dict) or not current:
            return False
        return any(_path_in(child, segments[1:]) for child in current.values())
    if not isinstance(current, dict) or part not in current:
        return False
    return _path_in(current[part], segments[1:])




def _results_path_value(
    results: dict[str, Any],
    path: str,
    data_report: Optional[dict[str, Any]] = None,
) -> tuple[bool, Any]:
    """The value at a contract path, and whether the path exists (read-only)."""
    source, _, rest = str(path).strip().partition(".")
    segments = [segment for segment in _REGISTRY_PATH_SPLIT.split(rest) if segment]
    if source == "data_report":
        if data_report is None:
            return False, None
        current: Any = data_report
    elif source == "results":
        current = results
    else:
        segments = [segment for segment in _REGISTRY_PATH_SPLIT.split(str(path).strip()) if segment]
        current = results
    segments = [_WILDCARD if _PLACEHOLDER_SEGMENT.match(segment) else segment for segment in segments]
    for part in segments:
        if part == _WILDCARD or not isinstance(current, dict) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _missing_requirement_reasons(
    results: dict[str, Any],
    missing: list[str],
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """A truthful reason for each missing display requirement path (round-1 ITR).

    A path can be missing because the analysis never recorded it, or because it
    recorded an empty value: x1mtheff_itr's results.estimates.M7.
    subgroup_value_parity is an empty dict, which the availability predicate
    correctly treats as missing (tables._build_subgroup_values returns None) but
    the empty reason made it look like an availability bug.  The value predicate
    lives in src.itr_contract (same owner as the ITR table builder).
    """
    reasons: dict[str, str] = {}
    for path in missing:
        found = False
        value: Any = None
        for alternative in str(path).split("|"):
            found, value = _results_path_value(results, alternative, data_report)
            if found:
                break
        if found and str(path).endswith("subgroup_value_parity"):
            try:
                from src.itr_contract import subgroup_value_parity_problems

                problems = subgroup_value_parity_problems(value)
            except Exception:  # noqa: BLE001 - a missing helper cannot hide the reason
                problems = []
            if problems:
                reasons[path] = problems[0]
                continue
        if found and value in (None, "", [], {}):
            # Round 3 ho_psy_interest: results.measurement_results.P6_invariance
            # is recorded as an EMPTY list.  The requirement predicate correctly
            # treats that as missing, but "absent from the recorded artifacts"
            # would blame artifact plumbing when the analysis recorded no
            # results.  Name the recorded emptiness instead.
            reasons[path] = (
                str(path)
                + " is recorded but empty: the analysis recorded no results for it"
            )
            continue
        reasons[path] = str(path) + " is absent from the recorded artifacts"
    return reasons

def _fallback_key_for(entry: dict[str, Any]) -> Optional[str]:
    helper = str(entry.get("helper") or "")
    return helper if helper in globals().get("FALLBACK_BUILDERS", {}) else None


def _display_artifact_present(entry: dict[str, Any], results: dict[str, Any]) -> bool:
    """Whether the run produced this display's graphic/table (artifact only)."""
    output_dir = str(results.get("output_dir") or "")
    display_id = str(entry.get("id") or "")
    available = _available_display_ids(results)
    if output_dir and entry.get("kind") == "figure":
        graphic = str(entry.get("graphic") or (display_id + ".pdf"))
        for candidate in (
            os.path.join(output_dir, graphic),
            os.path.join(output_dir, "output", graphic),
        ):
            if os.path.isfile(candidate):
                return True
    if output_dir and entry.get("kind") == "table":
        table = str(entry.get("file") or ("tables/" + display_id + ".tex"))
        for candidate in (
            os.path.join(output_dir, table),
            os.path.join(output_dir, "output", table),
        ):
            if os.path.isfile(candidate):
                return True
    return display_id in available


def _recorded_figure_present(output_dir: str, entry: dict[str, Any]) -> bool:
    """The figure predicate generate_missing_displays uses: recorded sidecar + PDF.

    A sidecar or a manifest entry alone is not a figure (J19): the recorded
    sidecar must say recorded=true AND the graphic must exist on disk.
    """
    display_id = str(entry.get("id") or "")
    if not output_dir or not display_id:
        return False
    root = str(output_dir)
    sidecar_name = os.path.basename(
        str(entry.get("sidecar") or sidecar_filename(str(entry.get("graphic") or (display_id + ".pdf"))))
    )
    payload = _read_json(os.path.join(root, sidecar_name))
    if not isinstance(payload, dict) or payload.get("recorded") is not True:
        return False
    graphic = os.path.basename(str(entry.get("graphic") or (display_id + ".pdf")))
    return os.path.isfile(os.path.join(root, graphic))


def _table_build_status(
    display_id: str,
    spec: dict[str, Any],
    results: dict[str, Any],
    data_report: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """The table builder's own availability predicate (tablesmith H12), or None."""
    try:
        from . import tables as table_module
    except ImportError:  # pragma: no cover - flat import path for scripts
        try:
            import tables as table_module  # type: ignore[no-redef]
        except ImportError:
            return None
    builder = getattr(table_module, "table_display_status", None)
    if builder is None:
        return None
    try:
        status = builder(display_id, spec, results, data_report=data_report)
    except Exception as exc:  # noqa: BLE001 - a builder error is a retry reason, not a crash
        return {"display_id": display_id, "available": False, "reason": type(exc).__name__ + ": " + str(exc)}
    return status if isinstance(status, dict) else None


def display_requirement_status(
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]] = None,
    *,
    output_dir: Optional[str] = None,
) -> list[dict[str, Any]]:
    """After ANALYZING: per required display, are its arrays/artifacts recorded?

    Returns one record per required display: id, kind, producer, requires,
    present (satisfied requirements), missing (the exact result paths that are
    absent), fallback (the host-side builder key when one is registered),
    build_reason (the table builder's own reason, tablesmith H12), available
    (the artifact exists: a recorded sidecar + graphic on disk for a figure, or
    the production builder can build the table), and action: "present",
    "fallback" (artifact missing, arrays recorded) or "retry" (arrays missing
    too: the Analyst gets one classified retry).

    ONE availability predicate: display_availability() wraps this function for
    the release path; generate_missing_displays uses the same figure predicate.
    """
    spec = spec if isinstance(spec, dict) else {}
    results = results if isinstance(results, dict) else {}
    records: list[dict[str, Any]] = []
    try:
        entries = required_displays_for(spec)
    except (TypeError, ValueError):
        return records
    for entry in entries:
        display_id = str(entry.get("id") or "")
        registered = display_producer(display_id) or {}
        requires = [str(path) for path in (registered.get("requires") or [])]
        missing = [
            path for path in requires
            if not any(
                _results_path_present(results, alternative, data_report)
                for alternative in path.split("|")
            )
        ]
        present = [path for path in requires if path not in missing]
        satisfied = not missing
        build: Optional[dict[str, Any]] = None
        if satisfied and entry.get("kind") == "table" and data_report is not None:
            # H12/J2: the table is buildable only when the production builder
            # accepts the recorded shape.  The display contract and the builder
            # share this one predicate, so a buildable CAL item table is no
            # longer reported as a retry.
            build = _table_build_status(display_id, spec, results, data_report)
            if build is not None:
                satisfied = bool(build.get("available", True))
        fallback = None
        if satisfied:
            if entry.get("kind") == "figure":
                fallback = _fallback_key_for(entry)
            elif entry.get("kind") == "table":
                fallback = "tables.build_apa_table"
        if entry.get("kind") == "figure" and output_dir:
            available = _recorded_figure_present(str(output_dir), entry)
        elif entry.get("kind") == "table" and build is not None:
            available = bool(build.get("available"))
        else:
            available = bool(_display_artifact_present(entry, results)) if satisfied else False
        if satisfied:
            action = "present" if available else "fallback"
        else:
            action = "retry"
        missing_reasons = _missing_requirement_reasons(results, missing, data_report)
        build_reason = str((build or {}).get("reason") or "")
        record: dict[str, Any] = {
            "id": display_id,
            "kind": entry.get("kind"),
            "required": bool(entry.get("required", True)),
            "producer": registered.get("producer"),
            "requires": requires,
            "present": present,
            "missing": missing,
            "missing_reasons": missing_reasons,
            "fallback": fallback if action == "fallback" else None,
            "available": available,
            "action": action,
            "reason": build_reason or " | ".join(missing_reasons.values()),
            "build_reason": build_reason,
            "artifact": str(entry.get("graphic") or entry.get("file") or ""),
        }
        records.append(record)
    return records


def display_availability(
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    output_dir: str,
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, dict[str, Any]]:
    """display_id -> availability record (the release path's ONE predicate)."""
    return {
        str(record["id"]): record
        for record in display_requirement_status(
            spec, results, data_report, output_dir=output_dir
        )
    }


def classified_display_retry(
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """The ONE classified retry payload for missing display arrays (4.1).

    After ANALYZING the orchestrator calls this once. retry_required is true
    when at least one required display's arrays are absent; displays carries
    the exact missing result paths so the retry is classified (the Analyst is
    asked to record those arrays, not to redo the analysis). The host-side
    fallback owns the displays whose arrays ARE recorded; they are listed
    separately and are not part of the retry.
    """
    records = display_requirement_status(spec, results, data_report)
    retry = [record for record in records if record["action"] == "retry"]
    fallback = [record for record in records if record["action"] == "fallback"]
    return {
        "retry_required": bool(retry),
        "displays": retry,
        "missing_arrays": {
            record["id"]: list(record["missing"]) for record in retry
        },
        "fallback_displays": [record["id"] for record in fallback],
        "present_displays": [record["id"] for record in records if record["action"] == "present"],
        "attempts": 1,
        "instructions": (
            "Record the missing result arrays for these displays, then save "
            "results.json; do not redraw figures and do not fabricate values."
            if retry
            else "No display retry is needed: every required display's arrays are recorded."
        ),
    }


def display_citation_for(display: dict[str, Any], *, number: Optional[int] = None) -> str:
    """A deterministic citation that names what the display shows (4.5).

    Reads the sidecar encodings/estimand (never the Writer's prose):
    "Figure 1 shows the distribution of estimated propensity scores by group."
    Never "for these estimates": that sentence claimed a figure showed
    estimates when the display showed propensity scores (H16).
    """
    display = display if isinstance(display, dict) else {}
    kind = str(display.get("kind") or "")
    module = _display_text_module()
    if kind == "table":
        label = f"Table {int(number)}" if number is not None else "Table"
        subject = str(display.get("citation") or "").strip()
        if module is not None:
            view = dict(display)
            if not subject:
                view["citation"] = module.citation_phrase(display)
            return module.table_citation_sentence(view, number=number)
        if not subject:
            title = str(display.get("title") or "").strip().rstrip(".")
            subject = (title[:1].lower() + title[1:]) if title else "the results"
        return f"{label} reports {subject}."
    label = f"Figure {int(number)}" if number is not None else "Figure"
    subject = str(display.get("citation") or "").strip()
    if not subject:
        subject = _citation_subject_from_sidecar(display)
    if module is not None:
        view = dict(display)
        view["citation"] = subject
        return module.figure_citation_sentence(view, number=number)
    return f"{label} shows {subject}."


def _citation_subject_from_sidecar(display: dict[str, Any]) -> str:
    """Derive what a figure shows from its recorded encodings, never its prose."""
    kind = str(display.get("kind") or "")
    estimand = str(display.get("estimand") or "").lower()
    title_lower = str(display.get("title") or "").lower()
    mapping = {
        "overlap": "the distribution of estimated propensity scores by group",
        "roc_pr": "receiver operating characteristic and precision-recall curves by model",
        "calibration": "calibration of the predicted probabilities",
        "attribution": "feature attributions as mean absolute SHAP values",
        "forest": "effect estimates with confidence intervals by estimator",
        "love": "standardized mean differences before and after adjustment",
        "loadings": "standardized factor loadings with confidence intervals",
        "dif": "DIF effect sizes against the flagging thresholds",
        "psychometric_info": "test information and conditional standard error across the latent trait",
        "policy_values": "the estimated college-attendance probabilities by assignment rule"
        if "attendance" in title_lower and "college" in title_lower
        else "estimated policy values with confidence intervals",
        "policy_tree": "the learned treatment rule",
        "partial_dependence": "partial dependence of the predicted probabilities",
    }
    if kind in mapping:
        return mapping[kind]
    if any(token in estimand for token in ("att", "ate", "average_treatment_effect", "average treatment effect", "causal_effect")):
        return "effect estimates with confidence intervals by estimator"
    if "feature_importance" in estimand or "shap" in estimand:
        return "feature attributions as mean absolute SHAP values"
    if "policy_value" in estimand:
        return "estimated policy values with confidence intervals"
    if "policy_rule" in estimand:
        return "the learned treatment rule"
    if "propensity" in estimand:
        return "the distribution of estimated propensity scores by group"
    if "calibration" in estimand:
        return "calibration of the predicted probabilities"
    if "roc" in estimand:
        return "discrimination and precision-recall curves by model"
    if "standardized_loading" in estimand:
        return "standardized factor loadings with confidence intervals"
    if "dif" in estimand:
        return "DIF effect sizes against the flagging thresholds"
    title = str(display.get("title") or "").strip().rstrip(".")
    if not title:
        return "the results"
    module = _display_text_module()
    if module is not None:
        return module.sentence_case(title)
    return title[:1].lower() + title[1:]



def spec_family(spec: Optional[dict[str, Any]]) -> str:
    """The display family a locked spec belongs to."""
    spec = spec if isinstance(spec, dict) else {}
    task_type = str(spec.get("task_type") or "").strip().lower()
    if task_type in _FAMILY_BY_TASK_TYPE:
        return _FAMILY_BY_TASK_TYPE[task_type]
    declared = str(spec.get("display_family") or "").strip().lower()
    return declared if declared in FAMILIES else ""


def default_plan(family: str) -> dict[str, list[dict[str, Any]]]:
    """The canonical plan for a family (deep copy, safe to mutate)."""
    import copy

    plan = DEFAULT_DISPLAY_PLANS.get(family) or {"main": [], "appendix": []}
    return copy.deepcopy(plan)


def _normalise_plan_entry(
    entry: Any,
    *,
    family: str,
    order: int,
    defaults: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if isinstance(entry, str):
        if entry not in defaults:
            raise ValueError(f"unknown display id {entry!r} for family {family!r}")
        normal = dict(defaults[entry])
        normal["order"] = order
        return normal
    if not isinstance(entry, dict):
        raise ValueError(f"display entry {entry!r} is not a mapping or a display id")
    display_id = str(entry.get("id") or "").strip()
    if not display_id:
        raise ValueError(f"display entry {entry!r} has no id")
    kind = str(
        entry.get("kind")
        or (
            "figure"
            if display_id.startswith(("pred_fig", "cau_fig", "itr_fig", "psy_fig", "fig_"))
            else "table"
        )
    )
    base = dict(defaults.get(display_id) or {})
    base.update({key: value for key, value in entry.items() if value is not None})
    base["id"] = display_id
    base["kind"] = kind
    base.setdefault("family", family)
    base["required"] = bool(base.get("required", True))
    base["main_text"] = bool(base.get("main_text", base["required"]))
    base["order"] = int(entry.get("order") or order)
    if kind == "figure":
        base.setdefault("graphic", display_id + ".pdf")
        base.setdefault("sidecar", sidecar_filename(base["graphic"]))
        base.setdefault("note", "")
    else:
        base.setdefault("file", "tables/" + display_id + ".tex")
        base.setdefault("note", base.get("stipend") or "")
    base.setdefault("title", display_id.replace("_", " ").title())
    return base


def required_displays_for(spec: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    """The spec's required displays, normalized; the family default if absent.

    A locked spec lists its displays under "required_displays". When the key is
    absent (an old or unfrozen spec), the family's section 3.1 plan is used so
    the check still has something to be missing from; display_plan() reports
    which source it used.
    """
    spec = spec if isinstance(spec, dict) else {}
    family = spec_family(spec)
    defaults = {entry["id"]: entry for entry in default_plan(family)["main"]} if family else {}
    raw = spec.get("required_displays")
    entries: list[dict[str, Any]] = []
    if isinstance(raw, list) and raw:
        for index, item in enumerate(raw):
            entries.append(
                _normalise_plan_entry(item, family=family, order=index + 1, defaults=defaults)
            )
    elif family:
        entries = [dict(entry) for entry in default_plan(family)["main"]]
    seen: set[str] = set()
    module = _display_text_module()
    dataset_name = spec.get("dataset")
    for entry in entries:
        if entry["id"] in seen:
            raise ValueError(f"duplicate display id {entry['id']!r} in the display plan")
        seen.add(entry["id"])
        if module is not None:
            # The frozen dev/HO-3 spec JSON is never edited; the plan entry gets
            # its reader noun phrase from the prose registry here.
            phrase = str(module.CITATION_BY_DISPLAY_ID.get(str(entry["id"]), ""))
            entry.setdefault("citation", phrase)
            # Batch 56a-2b: a citation that is its id's phrase (set here, or taken
            # over from the default plan) gets a generated run's words. The
            # entries are copies, so neither the spec nor the default plan changes.
            if phrase and entry.get("citation") == phrase:
                entry["citation"] = dataset_texts.substitute_fixed(
                    "phrase:" + str(entry["id"]), phrase, dataset_name
                )
    return entries


def appendix_displays_for(spec: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    """Optional online-appendix displays for the spec's family."""
    family = spec_family(spec if isinstance(spec, dict) else {})
    if not family:
        return []
    return [dict(entry) for entry in default_plan(family)["appendix"]]


def required_display_ids(spec: Optional[dict[str, Any]]) -> list[str]:
    return [entry["id"] for entry in required_displays_for(spec)]


def _artifact_stem(value: Any) -> str:
    name = os.path.basename(str(value or "").strip().replace("\\", "/"))
    for suffix in (".tex", ".pdf", ".png", ".jpg", ".jpeg", ".svg"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def _available_display_ids(results: Optional[dict[str, Any]]) -> dict[str, str]:
    """Ids the run produced, with the artifact that proves it.

    Presence is read from a display manifest when the run writes one
    (results["displays"] / ["display_ids"]), and otherwise from the artifacts
    the pipeline already records: sidecars, figures_generated and
    tables_generated. Never inferred from prose.
    """
    results = results if isinstance(results, dict) else {}
    available: dict[str, str] = {}

    def add(value: Any) -> None:
        display_id = str(value or "").strip()
        if not display_id:
            return
        display_id = re.sub(r"^fig_", "", display_id)
        available.setdefault(display_id, display_id)

    for key in ("display_ids", "displays", "required_displays_present"):
        raw = results.get(key)
        if isinstance(raw, dict):
            for display_id, record in raw.items():
                if isinstance(record, dict) and record.get("present") is False:
                    continue
                add(display_id)
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, str):
                    add(item)
                elif isinstance(item, dict):
                    add(item.get("id") or item.get("display_id"))

    for key in ("figure_sidecars", "sidecars"):
        raw = results.get(key)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    add(item.get("id"))
                    add(_artifact_stem(item.get("file")))
    for key in ("figures_generated", "figures", "tables_generated", "tables"):
        raw = results.get(key)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str):
                    add(_artifact_stem(item))
                elif isinstance(item, dict):
                    add(item.get("id"))
                    add(_artifact_stem(item.get("file") or item.get("path") or item.get("name")))
        elif isinstance(raw, dict):
            for name, record in raw.items():
                add(name)
                if isinstance(record, dict):
                    add(record.get("id"))
    return available
def _assembler_entry(
    entry: dict[str, Any],
    *,
    title: Optional[str] = None,
    note: Optional[str] = None,
    dataset_name: Any = None,
) -> dict[str, Any]:
    """The shape src/assembler.py consumes (Lead contract, 2026-11-02)."""
    shape: dict[str, Any] = {
        "kind": "figure" if entry.get("kind") == "figure" else "table",
        "id": entry["id"],
        "title": title or entry.get("title") or entry["id"],
        "note": note if note is not None else (entry.get("note") or ""),
        "required": bool(entry.get("required", True)),
        "main_text": bool(entry.get("main_text", entry.get("required", True))),
        "order": entry.get("order"),
        "family": entry.get("family", ""),
    }
    if shape["kind"] == "figure":
        shape["graphic"] = entry.get("graphic") or (entry["id"] + ".pdf")
        shape["sidecar"] = entry.get("sidecar") or sidecar_filename(shape["graphic"])
        shape["helper"] = entry.get("helper", "")
        shape["estimand"] = entry.get("estimand", "")
    else:
        shape["file"] = entry.get("file") or ("tables/" + entry["id"] + ".tex")
    # 4.5: the display citation is generated from the registry/encodings, not
    # from the Writer's prose; 4.1: appendix-only displays are flagged so the
    # assembler places them in the appendix, never in the main text.
    registered = display_producer(entry["id"]) or {}
    registered_citation = registered.get("citation") or ""
    if isinstance(registered_citation, str) and registered_citation:
        registered_citation = dataset_texts.substitute_fixed(
            "display:" + str(entry["id"]),
            registered_citation,
            dataset_name,
        )
    shape["citation"] = entry.get("citation") or registered_citation
    shape["appendix"] = bool(
        entry.get("appendix")
        or registered.get("appendix")
        or not bool(shape.get("main_text", True))
    )
    shape["decision"] = entry.get("decision") or ""
    return shape


def display_plan(
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """The required/present/missing display plan for a spec and a run.

    Returns a dict with:
      required        display ids, in plan order
      present         required ids whose artifact exists
      missing         required ids with no artifact (required_display_missing)
      entries         id -> assembler-shaped entry (title, note, graphic/file)
      appendix        optional online-appendix entries
      family          spec family
      source          "spec" when the spec carries required_displays, else "default_plan"
      main_text       main-text display ids
      excess_main_text main-text ids beyond the APA limit of 7
    """
    spec = spec if isinstance(spec, dict) else {}
    results = results if isinstance(results, dict) else {}
    dataset_name = spec.get("dataset")
    family = spec_family(spec)
    all_entries = required_displays_for(spec)
    not_est_ids: set[str] = set()
    try:
        from src.itr_contract import contract_not_estimable

        not_est_ids = {str(k) for k in contract_not_estimable(results)}
    except Exception:  # noqa: BLE001
        not_est_ids = set()
    # An optional online-appendix display (required=false) or a contract-verified
    # not_estimable display must never be part of plan["required"]/plan["missing"].
    entries = [
        entry
        for entry in all_entries
        if bool(entry.get("required", True)) and entry.get("id") not in not_est_ids
    ]
    optional_entries = [
        entry
        for entry in all_entries
        if not bool(entry.get("required", True)) and entry.get("id") not in not_est_ids
    ]
    available = _available_display_ids(results)
    sidecar_by_id = _sidecar_entries_by_id(results)
    assembler: dict[str, dict[str, Any]] = {}
    for entry in entries:
        sidecar = sidecar_by_id.get(entry["id"])
        title = None
        note = None
        if sidecar is not None:
            title = caption_title_for(sidecar) or None
            note = caption_note_for(sidecar) or None
        assembler[entry["id"]] = _assembler_entry(
            entry, title=title, note=note, dataset_name=dataset_name
        )
    required = [entry["id"] for entry in entries]
    present = [display_id for display_id in required if display_id in available]
    missing = [display_id for display_id in required if display_id not in available]
    main_text = [display_id for display_id in required if assembler[display_id].get("main_text")]
    appendix: list[dict[str, Any]] = []
    seen_appendix: set[str] = set(required)
    for entry in optional_entries + appendix_displays_for(spec):
        if entry["id"] in seen_appendix:
            continue
        seen_appendix.add(entry["id"])
        appendix_entry = _assembler_entry(entry, dataset_name=dataset_name)
        appendix_entry["required"] = False
        appendix_entry["main_text"] = False
        appendix_entry["appendix"] = True
        appendix.append(appendix_entry)
        # The assembler must recognise an appendix display as plan-owned so it
        # is placed in the appendix instead of being quarantined as an
        # unplanned image (4.2). It never enters required/main_text above.
        assembler[appendix_entry["id"]] = appendix_entry
    return {
        "required": required,
        "present": present,
        "missing": missing,
        "entries": assembler,
        "appendix": appendix,
        "family": family,
        "source": "spec" if isinstance(spec.get("required_displays"), list) and spec.get("required_displays") else "default_plan",
        "main_text": main_text,
        "excess_main_text": list(main_text[7:]),
    }


def display_entries(
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Assembler-shaped entries for every required display, in plan order."""
    plan = display_plan(spec, results)
    return [plan["entries"][display_id] for display_id in plan["required"]]


def _sidecar_entries_by_id(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    raw = results.get("figure_sidecars") or results.get("sidecars")
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            display_id = str(item.get("id") or "").strip()
            if not display_id:
                display_id = _artifact_stem(item.get("file"))
            if display_id:
                by_id.setdefault(re.sub(r"^fig_", "", display_id), item)
    return by_id
# ---------------------------------------------------------------------------
# APA captions generated from the sidecar (section 3.4)
# ---------------------------------------------------------------------------


def _plain_from_latex(text: Any) -> str:
    value = str(text if text is not None else "")
    replacements = (
        (r"\textbackslash{}", "\\"),
        (r"\textasciitilde{}", "~"),
        (r"\textasciicircum{}", "^"),
        (r"\&", "&"),
        (r"\%", "%"),
        (r"\$", "$"),
        (r"\#", "#"),
        (r"\_", "_"),
        (r"\{", "{"),
        (r"\}", "}"),
    )
    for source, target in replacements:
        value = value.replace(source, target)
    return value


def _apa_title_from(sidecar: dict[str, Any]) -> str:
    """The italic title in title case; never the old file-name stub."""
    title = str(sidecar.get("apa_title") or "").strip()
    if title:
        return title
    caption = str(
        sidecar.get("caption_plain") or _plain_from_latex(sidecar.get("caption")) or ""
    ).strip()
    estimand = _normalize_estimand(sidecar.get("estimand"), str(sidecar.get("file") or ""))
    fallback = {
        "calibration_curve": "Calibration of Predicted Probabilities",
        "confusion_matrix": "Confusion Matrix on the Held-Out Test Set",
        "roc_curves": "Receiver Operating Characteristic Curves",
        "roc_pr_curves": "ROC and Precision-Recall Curves",
        "precision_recall_curve": "Precision-Recall Curves",
        "feature_importance": "Feature Attribution",
        "partial_dependence": "Partial Dependence of Predicted Probabilities",
        "residual_plot": "Residual Plot",
    }.get(estimand)
    if fallback:
        return _title_case_plain(fallback)
    if caption:
        first = re.split(r"(?<=[.!?])\s+", caption, maxsplit=1)[0]
        first = re.sub(r"\s*\(n\s*=\s*[\d,]+\)\s*\.?$", "", first).strip().rstrip(".")
        if first:
            return _title_case_plain(first)
    stem = figure_key(sidecar.get("file"))
    return _title_case_plain(stem.replace("_", " ") or "Figure")


def _title_case_plain(text: str) -> str:
    small = {
        "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into",
        "of", "on", "or", "the", "to", "with", "vs", "via", "per",
    }
    words = re.sub(r"\s+", " ", str(text or "").strip()).split(" ")
    out: list[str] = []
    for index, word in enumerate(words):
        last = index == len(words) - 1
        pieces = re.split(r"([-/])", word)
        rebuilt: list[str] = []
        for piece in pieces:
            if piece in ("-", "/"):
                rebuilt.append(piece)
                continue
            if not piece:
                continue
            core = piece.strip(".,:;")
            if piece.isupper() or any(ch.isupper() for ch in piece[1:]):
                rebuilt.append(piece)
            elif core.lower() in small and index > 0 and not last:
                rebuilt.append(piece)
            else:
                head = piece[:1]
                rebuilt.append(head.upper() + piece[1:] if head.isalpha() else piece)
        out.append("".join(rebuilt))
    return " ".join(out)


def _apa_note_from(sidecar: dict[str, Any]) -> str:
    """The Note paragraph body, without the leading 'Note.' label."""
    note = str(sidecar.get("note") or "").strip()
    if note:
        return _plain_from_latex(note)
    caption = str(
        sidecar.get("caption_plain") or _plain_from_latex(sidecar.get("caption")) or ""
    ).strip()
    if caption:
        parts = re.split(r"(?<=[.!?])\s+", caption, maxsplit=1)
        if len(parts) == 2:
            return parts[1].strip()
        return caption
    return ""


def caption_title_for(sidecar: dict[str, Any]) -> str:
    """The APA title in title case, generated from the sidecar."""
    return _apa_title_from(sidecar if isinstance(sidecar, dict) else {})


def caption_note_for(sidecar: dict[str, Any]) -> str:
    """The APA Note paragraph ('Note. ...') generated from the sidecar."""
    note = _apa_note_from(sidecar if isinstance(sidecar, dict) else {})
    return ("Note. " + note).strip() if note else ""


def apa_caption_parts(sidecar: dict[str, Any], number: Optional[int] = None) -> dict[str, Any]:
    """Every piece of an APA figure caption, generated from the sidecar.

    The Writer may polish the note under the rewrite contract, but the title
    and the model/n numbers come from the sidecar and stay keys.
    """
    sidecar = sidecar if isinstance(sidecar, dict) else {}
    title = caption_title_for(sidecar)
    note = caption_note_for(sidecar)
    label = f"Figure {int(number)}" if number is not None else "Figure"
    title_tex = r"\textit{" + _latex_escape(title) + "}"
    note_body = note[len("Note. "):] if note.startswith("Note. ") else note
    note_tex = r"\textit{Note.} " + _latex_escape(note_body) if note_body else ""
    caption_tex = (
        r"\textbf{" + _latex_escape(label) + r".} " + title_tex
        if number is not None
        else title_tex
    )
    block_tex = (
        r"\textbf{" + _latex_escape(label) + "}"
        + r"\par\smallskip\noindent" + title_tex
        + (r"\par\smallskip\noindent" + note_tex if note_tex else "")
    )
    block_plain = "\n".join(part for part in (label, title, note) if part)
    return {
        "label": label,
        "number": int(number) if number is not None else None,
        "title": title,
        "title_tex": title_tex,
        "note": note,
        "note_tex": note_tex,
        "caption_tex": caption_tex,
        "block_tex": block_tex,
        "block_plain": block_plain,
    }


def caption_for(sidecar: dict[str, Any], *, number: Optional[int] = None) -> str:
    """The caption the Writer must use.

    Without a number this is the legacy one-line caption (unchanged, and still
    what finalize's deterministic caption regeneration writes). With a number it
    is the APA block: the bold figure number, the italic title-case title, and
    the Note paragraph.
    """
    if number is not None:
        return apa_caption_parts(sidecar, number)["block_plain"]
    return _caption_for_legacy(sidecar)
def figure_number_map(spec: Optional[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Display id -> {kind, number, order} in main-text first-mention order."""
    mapping: dict[str, dict[str, Any]] = {}
    figure_number = 0
    table_number = 0
    for index, entry in enumerate(required_displays_for(spec)):
        if not entry.get("main_text", True):
            continue
        if entry.get("kind") == "figure":
            figure_number += 1
            mapping[entry["id"]] = {"kind": "figure", "number": figure_number, "order": index + 1}
        else:
            table_number += 1
            mapping[entry["id"]] = {"kind": "table", "number": table_number, "order": index + 1}
    return mapping

# ---------------------------------------------------------------------------
# Host-side deterministic fallback: generate a required display from results
# ---------------------------------------------------------------------------


class _FallbackUnavailable(RuntimeError):
    """The results/artifacts do not hold what this display needs."""


_FALLBACK_MODEL_NAMES = {
    "LogisticRegression": "Logistic regression",
    "ElasticNet": "Elastic net",
    "RandomForest": "Random forest",
    "XGBoost": "XGBoost",
    "MLP": "Multilayer perceptron",
    "StackingEnsemble": "Stacking ensemble",
    "DecisionTree": "Decision tree",
    "GradientBoosting": "Gradient boosting",
}


def _display_model_name(name: Any) -> str:
    raw = "" if name is None else str(name).strip()
    if not raw:
        return ""
    if raw in _FALLBACK_MODEL_NAMES:
        return _FALLBACK_MODEL_NAMES[raw]
    if " " in raw or "-" in raw:
        return raw
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", raw) or raw


def _load_plot_helpers() -> Any:
    """Import the certified plotting module on the host side."""
    try:
        from . import plot_helpers as helpers

        return helpers
    except ImportError:  # pragma: no cover - flat import path for scripts
        import plot_helpers as helpers  # type: ignore[no-redef]

        return helpers


def _registry_labels(output_dir: str, data_report: dict[str, Any]) -> dict[str, str]:
    try:
        from .tables import variable_label_map
    except ImportError:  # pragma: no cover
        try:
            from tables import variable_label_map  # type: ignore[no-redef]
        except ImportError:
            return {}
    try:
        return variable_label_map(output_dir=output_dir, data_report=data_report) or {}
    except Exception:  # noqa: BLE001 - labels are presentation, never fatal
        return {}


def _factor_names(output_dir: str, data_report: dict[str, Any], factors: dict[str, list[str]]) -> dict[str, str]:
    """Readable names for the factors of a measurement model (Phase 1j WP5).

    A factor's name in the lavaan model is a code ("INT", "EFF") the label
    checks rightly refuse. The registry's item bank whose items are exactly the
    factor's indicators names it ("math_interest" -> "Math interest"); a factor
    no bank matches is "Factor k" in model order.
    """
    try:
        from .tables import _registry_dataset
    except ImportError:  # pragma: no cover
        try:
            from tables import _registry_dataset  # type: ignore[no-redef]
        except ImportError:
            _registry_dataset = None  # type: ignore[assignment]
    banks: dict[str, Any] = {}
    if _registry_dataset is not None:
        try:
            registry = _registry_dataset(output_dir, data_report) or {}
            declared = registry.get("item_banks")
            if isinstance(declared, dict):
                banks = declared
        except Exception:  # noqa: BLE001 - names are presentation, never fatal
            banks = {}
    by_items = {
        frozenset(str(item) for item in (bank.get("items") or [])): str(name)
        for name, bank in banks.items() if isinstance(bank, dict) and bank.get("items")
    }
    names: dict[str, str] = {}
    for index, (factor, items) in enumerate(factors.items(), start=1):
        bank = by_items.get(frozenset(items))
        names[factor] = bank.replace("_", " ").capitalize() if bank else "Factor " + str(index)
    return names


def _read_artifact(output_dir: str, name: str) -> dict[str, Any]:
    payload = _read_json(os.path.join(output_dir, name))
    return payload if isinstance(payload, dict) else {}


def _read_data_report(output_dir: str) -> dict[str, Any]:
    payload = _read_json(os.path.join(output_dir, "data_report.json"))
    if isinstance(payload, dict):
        return payload
    manifest = _read_json(os.path.join(output_dir, "data_manifest.json"))
    return manifest if isinstance(manifest, dict) else {}


def _readable_feature(code: Any, labels: dict[str, str]) -> Optional[str]:
    raw = str(code or "").strip()
    if not raw:
        return None
    if raw in labels:
        return labels[raw]
    base = raw.split("_", 1)[0]
    if base in labels:
        return labels[base]
    # Single/two-letter analysis-frame placeholders ("y", "t", "w", "x", "z")
    # and internal column aliases are pipeline tokens, never reader-facing words.
    if (
        len(raw) <= 2
        or raw.lower() in {"outcome", "treatment", "treat", "weight", "cluster", "target"}
        or re.match(r"^[A-Z]{1,3}\d{1,3}", raw)
        or raw_codes.is_active_code(raw)
        or raw_codes.is_active_code(base)
    ):
        return None
    return raw.replace("_", " ")


#: I39 (Phase 1g section 3.4): the tag's regex held literal backspace bytes
#: where \b was meant, and 720ac1c's "fix" wrote a literal backslash-b.  These
#: patterns are the corrected detector: a raw variable code (X1SES), a
#: snake_case/dotted machine key (P3_cfa_numeric_sensitivity), and a display id
#: respelled with spaces ("cau fig2 love").
_RAW_CODE_FALLBACK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[A-Z]{1,3}\d{1,3}[A-Za-z0-9_]*\b"),
    re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b"),
    re.compile(r"\b[a-z][a-z0-9]{1,6}\s+(?:fig|tab)\s*\d+\s+[a-z]+\b"),
)


def _label_embeds_raw_code(label: str) -> bool:
    """True when a would-be registry label itself contains a variable code.

    The dataset registry's label for X1SESQ5 is "Quintile coding of X1SES":
    passing it through put the raw code X1SES into the APA note, and the
    plot helper rejected the figure (INV smoke cell, psy_fig2_dif). A label
    that embeds a code is not a readable label.
    """
    text = str(label or "")
    if not text:
        return False
    if raw_codes.search_active_code(text) is not None:
        return True
    try:
        from src.plot_helpers import looks_like_raw_code
    except Exception:  # noqa: BLE001 - helper module absent: regex fallback
        looks_like_raw_code = None
    if looks_like_raw_code is not None:
        try:
            if looks_like_raw_code(text):
                return True
        except Exception:  # noqa: BLE001
            pass
    return any(pattern.search(text) for pattern in _RAW_CODE_FALLBACK_PATTERNS)


def _analysis_n(results: dict[str, Any], data_report: dict[str, Any]) -> int:
    # Phase 1j WP5: when the analysis engine supplied the estimates, the figure's
    # n is the population every method was estimated on, not the analytic n.
    engine = results.get("engine")
    if isinstance(engine, dict) and engine.get("status") == "ok":
        population_record = engine.get("population")
        population: dict[str, Any] = population_record if isinstance(population_record, dict) else {}
        n = population.get("n")
        if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0:
            return int(n)
    for candidate in (
        results.get("analytic_n"),
        data_report.get("analytic_n"),
        data_report.get("n_train"),
    ):
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and candidate > 0:
            return int(candidate)
    treated = results.get("n_treated")
    control = results.get("n_control")
    if isinstance(treated, (int, float)) and isinstance(control, (int, float)):
        return int(treated + control)
    if isinstance(data_report.get("n_test"), (int, float)):
        return int(data_report["n_test"])
    raise _FallbackUnavailable("no sample size (analytic_n / n_treated+n_control / n_test) is recorded")


def _partition_n(
    results: dict[str, Any], data_report: dict[str, Any], partition: str
) -> Optional[int]:
    """The n of the partition a figure plots (section 4.5, I18).

    The 1f ITR policy-values figure recorded the full analytic n (17,335) beside
    partition ''test''; the test split is 3,397.  A figure's n must be the n of
    the partition it plots, never the whole sample the split was drawn from.
    """
    key = str(partition or "").strip().lower()
    if key in ("test", "held-out test split", "held out test split", "test split"):
        for candidate in (data_report.get("n_test"), results.get("n_test")):
            if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and candidate > 0:
                return int(candidate)
    elif key in ("train", "training", "training sample", "train split"):
        for candidate in (data_report.get("n_train"), results.get("n_train")):
            if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and candidate > 0:
                return int(candidate)
    return None


def _common_metadata(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    family: str,
    *,
    model: str,
    sample: Optional[str] = None,
    partition: Optional[str] = None,
    n: Any = None,
) -> dict[str, Any]:
    """Shared sidecar fields. ``n``: the analysed n of the block the figure
    draws (Phase 1j WP5: a CFA or GRM figure reports its own model's n, not the
    analytic n); without it, _analysis_n."""
    if family in ("causal", "itr"):
        default_sample = "analytic sample"
    elif family == "prediction":
        default_sample = "held-out test split"
    else:
        default_sample = "analytic sample"
    return {
        "id": entry["id"],
        "model": model,
        "estimand": entry.get("estimand") or "other",
        "sample": sample or default_sample,
        "partition": partition if partition is not None else "full",
        "n": int(n) if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0
        else _analysis_n(results, data_report),
    }


def _fallback_forest(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    estimates = results.get("estimates")
    if not isinstance(estimates, dict):
        raise _FallbackUnavailable("results.estimates is absent")
    rows: list[dict[str, Any]] = []
    shown_names: set[str] = set()
    for name in sorted(estimates, key=lambda item: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(item))]):
        row = estimates.get(name)
        if not isinstance(row, dict):
            continue
        # Phase 1j N2: M1_additive is a labelled sensitivity of M1, not a
        # headline estimator; the headline figure draws the method records only.
        # (The estimates table shows it beside M1.)
        if row.get("role") == "sensitivity" or row.get("headline_eligible") is False:
            continue
        estimate = next(
            (row.get(key) for key in ("point_estimate", "ate", "estimate") if isinstance(row.get(key), (int, float))),
            None,
        )
        lower, upper = row.get("ci_lower"), row.get("ci_upper")
        if estimate is None or lower is None or upper is None:
            continue
        method = str(row.get("method_name") or name)
        clean_method = re.sub(r"^M\d+\s*", "", method)
        label = f"{name} {clean_method}".strip()
        rows.append(
            {"label": label, "estimate": float(estimate), "ci_lower": float(lower), "ci_upper": float(upper)}
        )
        shown_names.add(str(name))
    if not rows:
        raise _FallbackUnavailable("no estimator in results.estimates has an estimate and 95% CI")
    outcome_type = str(data_report.get("outcome_type") or "")
    # Phase 1j WP5: the label names the run's own estimand and outcome. It read
    # "college attendance" for every binary outcome and the display plan's
    # estimand (ATE) for an ATT run.
    engine_record = results.get("engine")
    engine: dict[str, Any] = engine_record if isinstance(engine_record, dict) else {}
    engine_ok = engine.get("status") == "ok"
    plan_record = engine.get("plan")
    plan: dict[str, Any] = plan_record if isinstance(plan_record, dict) else {}
    outcome_label: Optional[str] = None
    for cand_outcome in (
        data_report.get("outcome_variable"),
        results.get("outcome_variable"),
        plan.get("outcome"),
    ):
        cand_str = str(cand_outcome or "").strip()
        if cand_str:
            resolved_lbl = _readable_feature(cand_str, labels)
            if resolved_lbl:
                outcome_label = resolved_lbl
                break
    raw_est_field = str(results.get("estimand") or "").strip()
    is_descriptive_gap = raw_est_field.upper() in ("DID_GAP_CHANGE", "COHORT_GAP_CHANGE") or str(
        results.get("design_type") or ""
    ).lower() in ("did_cross_cohort", "descriptive_cohort_gap")
    raw_estimand = raw_est_field if (engine_ok or is_descriptive_gap) else ""
    _estimand_human = {
        "DID_GAP_CHANGE": "cross-cohort rank-gap difference",
        "COHORT_GAP_CHANGE": "cross-cohort gap difference",
    }
    estimand = _estimand_human.get(raw_estimand, raw_estimand)
    effect = "Estimated " + estimand if estimand else "Estimated treatment effect"
    x_label = effect + (" on " + outcome_label if outcome_label else "")
    if outcome_type == "binary":
        x_label += " (probability points)"
    not_shown = [
        str(name) for name, row in estimates.items()
        if str(name) not in shown_names
        and not (isinstance(row, dict) and (row.get("role") == "sensitivity" or row.get("headline_eligible") is False))
    ]
    helpers = _load_plot_helpers()
    metadata = _common_metadata(entry, results, data_report, family, model="candidate estimators")
    if estimand:
        metadata["estimand"] = estimand
    kwargs = dict(rows=rows, out_dir=None, x_label=x_label, title=entry.get("title"), **metadata)
    if not_shown:
        kwargs["note"] = "Not shown (no estimate with a 95% CI): " + ", ".join(not_shown) + "."
    return helpers.forest_plot, kwargs


def _balance_block(results: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    diagnostics = results.get("balance_diagnostics")
    if not isinstance(diagnostics, dict) or not diagnostics:
        raise _FallbackUnavailable("results.balance_diagnostics is absent")
    for name in ("M2", "M3", "M4", "M1"):
        candidate = diagnostics.get(name)
        if isinstance(candidate, dict) and isinstance(candidate.get("pre_adjustment_smd"), dict):
            return name, candidate
    for name, candidate in diagnostics.items():
        if isinstance(candidate, dict) and isinstance(candidate.get("pre_adjustment_smd"), dict):
            return name, candidate
    raise _FallbackUnavailable("balance diagnostics record no pre/post SMD maps")


def _fallback_love(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    name, block = _balance_block(results)
    pre = block.get("pre_adjustment_smd") or {}
    post = block.get("post_adjustment_smd") or {}
    rows: list[dict[str, Any]] = []
    for key in pre:
        if not isinstance(pre.get(key), (int, float)):
            continue
        key_str = str(key)
        direct_label = labels.get(key_str) or labels.get(key_str.lower())
        if direct_label:
            base = key_str
            variable_label = _readable_feature(key_str, labels)
            suffix = ""
        else:
            base = key_str.split("_", 1)[0]
            variable_label = _readable_feature(base, labels)
            suffix = key_str[len(base) + 1:] if "_" in key_str else ""
        if variable_label is None:
            continue
        if suffix and not re.fullmatch(r"[\d.]+", suffix):
            # Replace sanitized dummy underscores (e.g. Amer_Indian_Alaska_Native_non_Hispanic)
            # with readable level text, preferring exact normalized match in value_labels.
            cleaned_suffix = re.sub(r"\s+", " ", suffix.replace("_", " ")).strip()
            vlabels = (data_report.get("value_labels") or {}).get(base) if isinstance(data_report, dict) else None
            if isinstance(vlabels, dict):
                norm_target = re.sub(r"[^a-z0-9]+", "", cleaned_suffix.lower())
                for _code, _lbl in vlabels.items():
                    if re.sub(r"[^a-z0-9]+", "", str(_lbl).lower()) == norm_target:
                        cleaned_suffix = str(_lbl).strip()
                        break
            level_label = cleaned_suffix or variable_label
        else:
            level_label = variable_label
        post_value = post.get(key)
        rows.append(
            {
                "variable": variable_label,
                "level": level_label,
                "smd_pre": float(pre[key]),
                "smd_post": float(post_value) if isinstance(post_value, (int, float)) else None,
            }
        )
    if not rows:
        raise _FallbackUnavailable("balance diagnostics have no named covariates to plot")
    estimates = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    method = estimates.get(name) if isinstance(estimates.get(name), dict) else {}
    model = str(method.get("method_name") or f"Propensity-score balance ({name})")
    top_n = None if "a1" in entry["id"] or "all " in str(entry.get("title") or "").lower() else 20
    helpers = _load_plot_helpers()
    metadata = _common_metadata(entry, results, data_report, family, model=_display_model_name(model))
    return (
        helpers.love_plot,
        dict(rows=rows, out_dir=None, top_n=top_n, title=entry.get("title"), **metadata),
    )


def _true_pretrim_analytic_n(
    results: dict[str, Any], data_report: dict[str, Any]
) -> Optional[int]:
    """The pre-trimming analytic sample n (preferring data_report over overwritten results)."""
    raw_dr = data_report.get("analytic_n")
    if isinstance(raw_dr, (int, float)) and not isinstance(raw_dr, bool) and raw_dr > 0:
        return int(raw_dr)
    flow = results.get("participant_flow")
    stages = flow.get("stages") if isinstance(flow, dict) else None
    if isinstance(stages, dict):
        for stage_key in ("treatment_observed", "covariates_complete"):
            st = stages.get(stage_key)
            cand = st.get("n") if isinstance(st, dict) else None
            if isinstance(cand, (int, float)) and not isinstance(cand, bool) and cand > 0:
                return int(cand)
    raw_res = results.get("analytic_n")
    if isinstance(raw_res, (int, float)) and not isinstance(raw_res, bool) and raw_res > 0:
        return int(raw_res)
    return None


# Default x-axis label for policy_values_plot; substituted for generated runs by _kwargs_for_run.
POLICY_VALUES_X_LABEL = "Estimated policy value (probability of college attendance)"


def _fallback_policy_values(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    estimates = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    m7 = estimates.get("M7") if isinstance(estimates.get("M7"), dict) else {}
    if not m7:
        raise _FallbackUnavailable("results.estimates.M7 (policy-value evaluation) is absent")
    rows: list[dict[str, Any]] = []
    learned = m7.get("policy_value")
    if isinstance(learned, (int, float)):
        rows.append({"label": "Learned rule", "value": float(learned)})
    treat_all, treat_none = m7.get("value_treat_all"), m7.get("value_treat_none")
    if isinstance(treat_all, (int, float)):
        rows.append({"label": "Treat all", "value": float(treat_all)})
    if isinstance(treat_none, (int, float)):
        rows.append({"label": "Treat none", "value": float(treat_none)})
    constants = [value for value in (treat_all, treat_none) if isinstance(value, (int, float))]
    if constants:
        rows.append({"label": "Best constant rule", "value": float(max(constants))})
    gain = m7.get("value_gain_vs_best_constant")
    gain_ci = (m7.get("gain_ci_lower"), m7.get("gain_ci_upper"))
    if isinstance(gain, (int, float)):
        row: dict[str, Any] = {"label": "Value gain vs. best constant", "value": float(gain)}
        if all(isinstance(value, (int, float)) for value in gain_ci):
            row["ci_lower"] = float(gain_ci[0])
            row["ci_upper"] = float(gain_ci[1])
        rows.append(row)
    if not rows:
        raise _FallbackUnavailable("M7 records no policy values")
    helpers = _load_plot_helpers()
    metadata = _common_metadata(
        entry,
        results,
        data_report,
        family,
        model="Doubly-robust policy learning",
        sample="analytic sample",
    )
    # The M7 policy values are cross-fitted over the analytic sample (the
    # Phase-1g ITR figures record n = 13,925, not a held-out split).  A recorded
    # evaluation n wins if the analysis writes one; when that evaluated n differs
    # from analytic_n (e.g. overlap-restricted evaluation), describe it accurately
    # as "evaluated sample" rather than "analytic sample".
    recorded_n = m7.get("n") or m7.get("evaluation_n") or m7.get("n_eval")
    if not (isinstance(recorded_n, (int, float)) and not isinstance(recorded_n, bool) and recorded_n > 0):
        recorded_n = _flow_evaluated_n(results, "M7")
    if not (isinstance(recorded_n, (int, float)) and not isinstance(recorded_n, bool) and recorded_n > 0):
        flow = results.get("participant_flow")
        if isinstance(flow, list):
            for step in flow:
                if isinstance(step, dict) and "m7" in str(step.get("stage") or step.get("label") or "").lower():
                    cand = step.get("n") or step.get("n_retained")
                    if isinstance(cand, (int, float)) and not isinstance(cand, bool) and cand > 0:
                        recorded_n = cand
                        break
    if isinstance(recorded_n, (int, float)) and not isinstance(recorded_n, bool) and recorded_n > 0:
        metadata["n"] = int(recorded_n)
    true_analytic = _true_pretrim_analytic_n(results, data_report)
    final_n = metadata.get("n")
    if (
        true_analytic is not None
        and isinstance(final_n, (int, float))
        and not isinstance(final_n, bool)
        and int(final_n) > 0
        and int(final_n) != int(true_analytic)
    ):
        metadata["sample"] = "evaluated sample"
    return (
        helpers.policy_values_plot,
        dict(
            values=rows,
            out_dir=None,
            title=entry.get("title"),
            x_label=POLICY_VALUES_X_LABEL,
            **metadata,
        ),
    )


#: Analysis-recorded null targeting outcomes: a constant-assignment leaf.
_NO_MEANINGFUL_RULE_TEXT = re.compile(
    r"no\s+meaningful\s+(?:targeting\s+)?rule|no\s+targeting\s+rule|"
    r"^\s*none\s*$|constant\s+assignment",
    re.IGNORECASE,
)


def _fallback_policy_tree(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    estimates = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    m6 = estimates.get("M6") if isinstance(estimates.get("M6"), dict) else {}
    text = m6.get("policy_rule_text")
    if not isinstance(text, str) or not text.strip():
        raise _FallbackUnavailable("results.estimates.M6.policy_rule_text is absent")
    feature_labels: dict[str, str] = {}
    for code in list(m6.get("rule_covariates_used") or []):
        base = str(code).split("_", 1)[0]
        label = _readable_feature(base, labels)
        if label:
            feature_labels[base] = label
            feature_labels[str(code)] = label
    helpers = _load_plot_helpers()
    note: Optional[str] = None
    try:
        rule = helpers.policy_rule_from_text(text, feature_labels=feature_labels)
    except Exception as exc:  # noqa: BLE001 - report why the parse failed
        # Phase 1i round 2 (ho_itr): the analysis may honestly record a null
        # targeting result ("no meaningful targeting rule").  That is a
        # single-leaf/constant-assignment rule, not an unparseable tree: the
        # required "Learned Policy Tree" display must still be drawable, and
        # drawing one leaf with the recorded rule text is truthful.  Anything
        # else still refuses (no fabricated structure).
        if not _NO_MEANINGFUL_RULE_TEXT.search(text):
            raise _FallbackUnavailable(f"policy_rule_text could not be parsed: {exc}") from exc
        recorded_value = m6.get("policy_value")
        rule = {"leaf": True, "action": "No targeting rule learned"}
        if (
            isinstance(recorded_value, (int, float))
            and not isinstance(recorded_value, bool)
        ):
            rule["value"] = float(recorded_value)
        note = (
            "The analysis recorded no meaningful targeting rule; the learned rule "
            "is a single constant-assignment leaf, so there is no split to draw."
        )
    metadata = _common_metadata(
        entry,
        results,
        data_report,
        family,
        model="Doubly-robust policy learning",
        sample="analytic sample",
    )
    recorded_n = m6.get("n")
    if not (isinstance(recorded_n, (int, float)) and not isinstance(recorded_n, bool) and recorded_n > 0):
        recorded_n = _flow_evaluated_n(results, "M6")
    if isinstance(recorded_n, (int, float)) and not isinstance(recorded_n, bool) and recorded_n > 0:
        metadata["n"] = int(recorded_n)
    true_analytic = _true_pretrim_analytic_n(results, data_report)
    train_n = _partition_n(results, data_report, "train")
    final_tree_n = metadata.get("n")
    if isinstance(final_tree_n, (int, float)) and not isinstance(final_tree_n, bool) and int(final_tree_n) > 0:
        if train_n is not None and int(final_tree_n) == int(train_n) and (
            true_analytic is None or int(final_tree_n) != int(true_analytic)
        ):
            metadata["partition"] = "train"
            metadata["sample"] = "training split"
        elif true_analytic is not None and int(final_tree_n) != int(true_analytic):
            metadata["sample"] = "evaluated sample"
    kwargs: dict[str, Any] = dict(rule=rule, out_dir=None, title=entry.get("title"), **metadata)
    if note:
        kwargs["note"] = note
    return helpers.policy_tree_plot, kwargs


def _recorded_attribution_n(results: dict[str, Any]) -> Optional[int]:
    """The recorded attribution-figure metadata n, when the analysis recorded it.

    A results record can carry a figures_metadata entry for the attribution
    figure whose n is the SHAP sample actually drawn (paired round-1: 1,000 of
    a 3,477-row test partition), which is more trustworthy than a
    results.shap_sample_n that echoes the partition size. The recorded sidecar
    file itself is not reachable from a results dict, so this only uses what
    the analysis recorded in results.
    """
    metadata = results.get("figures_metadata")
    records: list[dict[str, Any]] = []
    if isinstance(metadata, list):
        records = [item for item in metadata if isinstance(item, dict)]
    elif isinstance(metadata, dict):
        records = [item for item in metadata.values() if isinstance(item, dict)]
    for record in records:
        ident = str(record.get("id") or record.get("figure_id") or record.get("figure") or "")
        kind = str(record.get("kind") or "")
        if "attribution" not in ident.lower() and kind.lower() != "attribution":
            continue
        n = record.get("n")
        if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0:
            return int(n)
    return None


def _fallback_attribution(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    features = results.get("top_features")
    if not isinstance(features, list) or not features:
        raise _FallbackUnavailable("results.top_features is absent")
    rows: list[dict[str, Any]] = []
    for item in features:
        if not isinstance(item, dict):
            continue
        label = _readable_feature(item.get("feature"), labels)
        value = item.get("shap_mean_abs")
        if label is None or not isinstance(value, (int, float)):
            continue
        rows.append({"feature": label, "shap_mean_abs": float(value)})
    if not rows:
        raise _FallbackUnavailable("no feature in results.top_features has a readable label and |SHAP|")
    model = results.get("shap_model") or results.get("best_single_model") or results.get("best_model")
    if not isinstance(model, str) or not model:
        raise _FallbackUnavailable("results records no model that produced the SHAP values")
    metadata = _common_metadata(
        entry, results, data_report, family, model=_display_model_name(model), partition="test"
    )
    # Section 4.5: the attribution figure is computed on the test split, so its
    # n is the test partition's n, never the full analytic n (I18).  When the
    # analysis recorded the SHAP subsample ("shap_sample_n") the plotted n is
    # the subsample and the note names the partition's size beside it (the r2
    # paired/ho_pred figures labelled their 1,000-row SHAP sample as the split).
    partition_n = _partition_n(results, data_report, "test")
    shap_sample_n = results.get("shap_sample_n")
    # Round-1: the sidecar/note must disclose BOTH numbers — the rows the
    # attribution was computed on (shap_sample_n, the 1,000-row SHAP sample)
    # and the plotted partition size (partition_n, the 3,477-row test split).
    # The recorded "shap_sample_n" is usable only when it is smaller than the
    # partition; a record that just echoes the partition size is not a
    # subsample record, so the plotted n falls back to the partition (an
    # honest no-subsample reading).
    recorded_metadata_n = _recorded_attribution_n(results)
    rows_n = None
    if (recorded_metadata_n is not None and partition_n is not None
            and recorded_metadata_n < int(partition_n)):
        rows_n = recorded_metadata_n
    if rows_n is None and (isinstance(shap_sample_n, (int, float))
            and not isinstance(shap_sample_n, bool) and shap_sample_n > 0):
        rows_n = int(shap_sample_n)
        if partition_n is not None and rows_n > int(partition_n):
            rows_n = None
    if rows_n is None:
        rows_n = partition_n
    if rows_n is not None:
        metadata["n"] = int(rows_n)
    helpers = _load_plot_helpers()
    kwargs = dict(features=rows, out_dir=None, title=entry.get("title"), **metadata)
    if partition_n is not None:
        kwargs["partition_n"] = int(partition_n)
    return (helpers.attribution_plot, kwargs)


def _measurement(results: dict[str, Any]) -> dict[str, Any]:
    payload = results.get("measurement_results")
    return payload if isinstance(payload, dict) else {}


def _fallback_loadings(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    cfa = _measurement(results).get("P3_cfa")
    if not isinstance(cfa, dict) or not isinstance(cfa.get("loadings"), list) or not cfa["loadings"]:
        raise _FallbackUnavailable("measurement_results.P3_cfa.loadings is absent")
    items: list[dict[str, Any]] = []
    rows = [row for row in cfa["loadings"] if isinstance(row, dict)]
    # Phase 1j WP5: a multi-factor model is drawn grouped by factor, each item
    # named with its factor's readable name (the registry item bank), never the
    # model's factor code. A one-factor model is drawn as before.
    factors: dict[str, list[str]] = {}
    for row in rows:
        if row.get("factor"):
            factors.setdefault(str(row["factor"]), []).append(str(row.get("item")))
    factor_names = _factor_names("", data_report, factors) if len(factors) >= 2 else {}
    if factor_names:
        position = {factor: index for index, factor in enumerate(factors)}
        rows.sort(key=lambda row: position.get(str(row.get("factor") or ""), len(position)))
    for index, row in enumerate(rows):
        loading = row.get("est_std")
        se = row.get("se")
        if not isinstance(loading, (int, float)):
            continue
        label = _readable_feature(row.get("item"), labels) or f"Item {index + 1}"
        if factor_names.get(str(row.get("factor") or "")):
            label = factor_names[str(row["factor"])] + ": " + label
        item = {
            "item": label,
            "loading": float(loading),
        }
        if isinstance(se, (int, float)):
            item["ci_lower"] = float(loading) - 1.96 * float(se)
            item["ci_upper"] = float(loading) + 1.96 * float(se)
        items.append(item)
    if not items:
        raise _FallbackUnavailable("P3_cfa.loadings holds no numeric loadings")
    helpers = _load_plot_helpers()
    cfa_est = str(cfa.get("estimator") or "").strip().upper() if isinstance(cfa, dict) else ""
    cfa_model_label = (
        f"Confirmatory factor analysis ({cfa_est})"
        if cfa_est in {"MLR", "ML"}
        else "Ordinal confirmatory factor analysis (WLSMV)"
    )
    metadata = _common_metadata(
        entry, results, data_report, family, model=cfa_model_label,
        n=cfa.get("n") if isinstance(cfa, dict) else None,
    )
    note = (
        "Points are standardized loadings; horizontal lines are 95% confidence intervals "
        "computed as the recorded loading plus or minus 1.96 recorded standard errors "
        "(normal approximation), not intervals recorded by the analysis."
    )
    if factor_names:
        note += " Items are grouped by factor: " + "; ".join(factor_names.values()) + "."
    return (
        helpers.loadings_dotplot,
        dict(items=items, out_dir=None, title=entry.get("title"), note=note, **metadata),
    )


def _dif_analysed_n(block: dict[str, Any]) -> Optional[int]:
    """The number of students the recorded DIF facet actually analysed.

    The block's own "n" can be the model frame while a restricted facet runs
    on fewer groups: psy_hsls X1SESQ5 records n=18,472 but groups
    {"Fifth quintile": 5,021, "First quintile": 2,673, "nan": 10,778}, i.e.
    the analysed extremes are 7,694. A "nan"/missing group is students
    excluded from the facet, not part of its analysed n, so the analysed n is
    the sum of the non-missing group sizes when that sum is recorded and
    positive; otherwise the block n. Never the analytic sample n.
    """
    groups = block.get("groups") if isinstance(block, dict) else None
    if isinstance(groups, dict):
        counts = [
            int(value)
            for name, value in groups.items()
            if str(name).strip().lower() not in ("nan", "none", "missing", "")
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        ]
        if counts:
            return int(sum(counts))
    n = block.get("n") if isinstance(block, dict) else None
    if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0:
        return int(n)
    return None


def _fallback_dif(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    dif = _measurement(results).get("P5_dif")
    if not isinstance(dif, dict) or not dif:
        raise _FallbackUnavailable("measurement_results.P5_dif is absent")
    facets: dict[str, list[dict[str, Any]]] = {}
    group_labels: dict[str, str] = {}
    facet_ns: dict[str, int] = {}
    for grouping in sorted(dif):
        block = dif.get(grouping)
        if not isinstance(block, dict) or not isinstance(block.get("items"), list):
            continue
        # Never pass a raw variable code as a facet label: plot_helpers rejects
        # a raw code in the APA note, and the INV smoke cell blocked on
        # psy_fig2_dif exactly this way (the grouping variable X1SEX had no
        # registry label in the fallback's label map). A readable generic
        # label is honest; a raw code in reader-facing text is not.
        group_label = _readable_feature(grouping, labels) or ""
        if not group_label or _label_embeds_raw_code(group_label):
            group_label = "Grouping variable " + str(len(group_labels) + 1)
        group_labels[str(grouping)] = group_label
        rows: list[dict[str, Any]] = []
        for index, row in enumerate(block["items"]):
            if not isinstance(row, dict):
                continue
            effect = row.get("delta_pseudo_r2")
            if not isinstance(effect, (int, float)):
                continue
            rows.append(
                {
                    "item": (
                        _readable_feature(row.get("item"), labels)
                        if not _label_embeds_raw_code(
                            _readable_feature(row.get("item"), labels) or ""
                        )
                        else None
                    ) or f"Item {index + 1}",
                    "effect": float(effect),
                    "ci_lower": row.get("ci_lower"),
                    "ci_upper": row.get("ci_upper"),
                    "flagged": bool(row.get("flagged")) if row.get("flagged") is not None else None,
                }
            )
        if rows:
            facets[str(grouping)] = rows
            # Section 4.3: the facet's n is the n of the analysis that produced
            # the plotted effect sizes, not the analytic sample's n (the r2
            # psy_hsls figure note said n = 19,125 while the facets analysed
            # 18,472 and 7,694 students).
            recorded_n = _dif_analysed_n(block)
            if recorded_n is not None:
                facet_ns[group_label] = int(recorded_n)
    if not facets:
        raise _FallbackUnavailable("P5_dif holds no numeric DIF effect sizes")
    helpers = _load_plot_helpers()
    metadata = _common_metadata(entry, results, data_report, family, model="Differential item functioning models")
    kwargs: dict[str, Any] = dict(
        items=facets,
        out_dir=None,
        group_labels=group_labels,
        # Round-1: the helper derives the per-facet n from the RECORDED DIF
        # analyses themselves (never the analytic n and never a caller number).
        dif_record=dif,
        title=entry.get("title"),
        x_label="DIF effect size (McFadden ΔR²)",
        **metadata,
    )
    if facet_ns:
        # The helper maps the raw grouping keys to the registered facet labels.
        kwargs["facet_ns"] = facet_ns
    # Section 4.4: the drawn bands are the certified McFadden rule's
    # (DIF_DECISION_RULE in plot_helpers), the same key the stated rule comes
    # from -- never an unstated .10/.20 default.  A stub helper module in a
    # unit test has no rule; the helper's own default is the same rule.
    rule = getattr(helpers, "DIF_DECISION_RULE", None)
    if isinstance(rule, dict) and isinstance(rule.get("bands"), list):
        kwargs["bands"] = rule["bands"]
    return helpers.dif_dotplot, kwargs


def _fallback_psychometric_info(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    # Batch 49 (49.1): the optional by-group figure is not drawn from the
    # pooled curve (display_build_gate).
    gated = display_build_gate(entry)
    if gated is not None:
        raise _FallbackUnavailable(gated)
    grm = _measurement(results).get("P4_grm")
    if not isinstance(grm, dict):
        raise _FallbackUnavailable("measurement_results.P4_grm is absent (no IRT model was fitted)")
    theta = grm.get("theta_grid")
    information = grm.get("test_information")
    if not isinstance(theta, list) or not isinstance(information, list) or len(theta) != len(information):
        raise _FallbackUnavailable("P4_grm.theta_grid/test_information is absent or misaligned")
    # The fallback draws the full-scale test-information curve; the recorded
    # analyst figure labels that one series "Test information", which is also the
    # display title.  Keep the same label so title-series / citation checks read
    # one drawn series, not a dataset scale name the title does not claim.
    curve_label = "Test information"
    helpers = _load_plot_helpers()
    metadata = _common_metadata(
        entry, results, data_report, family, model="Graded response model",
        n=grm.get("n") if isinstance(grm, dict) else None,
    )
    # Phase 1j WP5: a title that names the conditional standard error gets the
    # SE curve too (1 / sqrt(information), on a second axis); the title is the
    # locked spec's, so the figure draws what it promises.
    title = str(entry.get("title") or "")
    mode = "information_and_se" if "standard error" in title.lower() else "information"
    return (
        helpers.psychometric_info_plot,
        dict(
            curves=[{"label": curve_label, "theta": theta, "information": information}],
            out_dir=None,
            mode=mode,
            title=entry.get("title"),
            **metadata,
        ),
    )


def _clean_scale_label(text: str) -> str:
    label = str(text or "").strip()
    if not label:
        return ""
    if (
        re.match(r"^[A-Z]{1,3}\d{1,3}", label)
        or raw_codes.search_active_code(label) is not None
    ):
        return ""
    return label


def _is_calibrated_record(block: Any) -> bool:
    """True when a block is the calibrated probability-scale result (round-1)."""
    if not isinstance(block, dict):
        return False
    if str(block.get("prediction_scale") or "").strip().lower() != "calibrated":
        return False
    if not str(block.get("model") or "").strip():
        return False
    brier = block.get("brier")
    return isinstance(brier, (int, float)) and not isinstance(brier, bool)


def _canonical_calibration_for_display(results: dict[str, Any]) -> Any:
    """The calibrated record a display must read, promoting a nested one.

    Round-1 ho_pred showed the failure: results.calibration held the RAW block
    (brier .1825, model null) while the calibrated block sat under
    results.probability_calibration.calibration_record (brier .0921, model
    XGBoost). The calibration figure must read calibrated bins, so a raw
    canonical record defers to a calibrated nested one; the production wiring
    promotes the canonical key too, and this keeps a display correct even when
    it runs on a pre-promotion results.json.
    """
    canonical = results.get("calibration")
    if _is_calibrated_record(canonical):
        return canonical
    probability = results.get("probability_calibration")
    if isinstance(probability, dict):
        for key in ("calibration_record", "calibration"):
            candidate = probability.get(key)
            if _is_calibrated_record(candidate):
                return candidate
    return canonical


def _fallback_calibration(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    calibration = _canonical_calibration_for_display(results)
    if not isinstance(calibration, dict):
        raise _FallbackUnavailable("results.calibration is absent")
    # Phase 1i I25: a calibration figure plots the CALIBRATED probabilities.
    # The production pipeline records calibrated bins under "bins"; a record
    # that separates them under "calibrated_bins" wins. A raw-only record is
    # drawn only when it says so, and the note then labels it raw.
    scale = "calibrated"
    bins_raw = calibration.get("calibrated_bins")
    if not isinstance(bins_raw, list) or not bins_raw:
        bins_raw = calibration.get("bins")
        scale = str(calibration.get("prediction_scale") or "calibrated").strip().lower()
        if scale not in ("calibrated", "raw"):
            scale = "calibrated"
    if not isinstance(bins_raw, list) or not bins_raw:
        raise _FallbackUnavailable(
            "results.calibration records only aggregate metrics; no per-bin predicted/observed rows"
        )
    bins: list[dict[str, Any]] = []
    for row in bins_raw:
        if not isinstance(row, dict):
            continue
        predicted = row.get("predicted", row.get("mean_predicted"))
        observed = row.get("observed", row.get("fraction_positive"))
        count = row.get("n", row.get("count"))
        if not all(isinstance(value, (int, float)) for value in (predicted, observed, count)):
            continue
        lower = row.get("ci_lower")
        upper = row.get("ci_upper")
        if not isinstance(lower, (int, float)):
            lower = max(0.0, float(observed) - 0.05)
        if not isinstance(upper, (int, float)):
            upper = min(1.0, float(observed) + 0.05)
        bins.append(
            {
                "predicted": float(predicted),
                "observed": float(observed),
                "n": int(count),
                "ci_lower": float(lower),
                "ci_upper": float(upper),
            }
        )
    if not bins:
        raise _FallbackUnavailable("results.calibration.bins holds no usable per-bin rows")
    edges = calibration.get("bin_edges")
    histogram = None
    if isinstance(edges, list) and len(edges) == len(bins) + 1:
        histogram = {"counts": [row["n"] for row in bins], "edges": [float(edge) for edge in edges]}
    model = calibration.get("model") if isinstance(calibration.get("model"), str) else "the fitted model"
    bin_total_n = sum(int(row["n"]) for row in bins if int(row["n"]) > 0)
    cal_n = bin_total_n if bin_total_n > 0 else _partition_n(results, data_report, "test")
    metadata = _common_metadata(
        entry,
        results,
        data_report,
        family,
        model=_display_model_name(model),
        partition="test",
        n=cal_n,
    )
    helpers = _load_plot_helpers()
    return (
        helpers.calibration_plot,
        dict(
            bins=bins,
            out_dir=None,
            histogram=histogram,
            calibration_intercept=calibration.get("calibration_intercept"),
            calibration_slope=calibration.get("calibration_slope"),
            prediction_scale=scale,
            title=entry.get("title"),
            **metadata,
        ),
    )


#: helper -> host-side fallback that can rebuild the figure from results.json.
FALLBACK_BUILDERS: dict[str, Any] = {
    "forest_plot": _fallback_forest,
    "love_plot": _fallback_love,
    "policy_values_plot": _fallback_policy_values,
    "policy_tree_plot": _fallback_policy_tree,
    "attribution_plot": _fallback_attribution,
    "loadings_dotplot": _fallback_loadings,
    "dif_dotplot": _fallback_dif,
    "psychometric_info_plot": _fallback_psychometric_info,
    "calibration_plot": _fallback_calibration,
}

#: Required displays the host-side fallback cannot build from results.json,
#: with the honest reason. These needs the Analyst to record the data.
FALLBACK_UNSUPPORTED: dict[str, str] = {
    # The roc fallback is wired (results.roc_curves or results.test_predictions);
    # a cell without either record genuinely cannot draw the curves.
    "overlap_plot": "the propensity-score distributions are not recorded in results.json",
    "partial_dependence_plot": "the partial-dependence curves are not recorded in results.json",
}


#: Phase 1j WP5: figures whose data the analysis engine records. When the
#: engine supplied the run's numbers (results["engine"]["status"] == "ok"),
#: these are always drawn here from the engine's records. An Analyst-drawn
#: version is moved to attempts/analyst_figures/, never kept: it shows the
#: Analyst's numbers, which the paper no longer reports.
ENGINE_FIGURE_HELPERS: dict[str, frozenset[str]] = {
    "causal": frozenset({"forest_plot", "love_plot", "overlap_plot"}),
    "psychometrics": frozenset({"loadings_dotplot", "dif_dotplot", "psychometric_info_plot"}),
}
ENGINE_FIGURE_ARCHIVE = os.path.join("attempts", "analyst_figures")

#: Batch 49 (49.1): optional displays the build path does not build, keyed on
#: the display id, with the reason their outcome records. "Test Information by
#: Group" needs the test information of each group, and nothing records it:
#: the psychometric engine computes the pooled curve only
#: (P4_grm.theta_grid, P4_grm.test_information) and the Analyst is told not to
#: compute these arrays. Built from the pooled curve, the figure repeated the
#: test information figure under a title that promises groups (round 110's
#: psychometric paper, p. 40). The entry stays in the catalog and the locked
#: specs; the figure is retired until a producer records information by group
#: and a builder draws it. Only an entry marked required: false is gated, so a
#: spec that requires the display is built as before and never meets a
#: blocking required_display_missing here. The Writer's display plan and spec
#: view leave out a gated display (src/agents/writer.py), so no sentence cites
#: or counts a figure the paper does not have (round 109's "Two appendix
#: figures" over a one-figure appendix).
UNBUILT_OPTIONAL_DISPLAYS: dict[str, str] = {
    "psy_fig_a2_information_by_group": (
        "not built: the analysis records no test information by group "
        "(measurement_results.P4_grm records the pooled curve only, when the "
        "model is fitted), so the figure cannot be what its title says"
    ),
}


def display_build_gate(entry: Any) -> Optional[str]:
    """Why the build path does not build this display, or None when it may.

    Batch 49 (49.1): keyed on the display id (UNBUILT_OPTIONAL_DISPLAYS), for
    an entry marked required: false only; a required entry is never gated.
    """
    if not isinstance(entry, dict):
        return None
    reason = UNBUILT_OPTIONAL_DISPLAYS.get(str(entry.get("id") or ""))
    if reason is None or bool(entry.get("required", True)):
        return None
    return reason


def _engine_fingerprint_for(entry: dict[str, Any], results: dict[str, Any]) -> str | None:
    """The engine record's fingerprint when this figure is drawn from it, else None."""
    engine = results.get("engine")
    if not isinstance(engine, dict) or engine.get("status") != "ok":
        return None
    kind = str(engine.get("kind") or "causal")
    if str(entry.get("helper") or "") not in ENGINE_FIGURE_HELPERS.get(kind, frozenset()):
        return None
    return str(engine.get("fingerprint") or "") or None


def _figure_paths(output_dir: str, entry: dict[str, Any]) -> tuple[str, str]:
    figure_id = str(entry.get("id") or "")
    sidecar = os.path.join(output_dir, os.path.basename(str(entry.get("sidecar") or sidecar_filename(figure_id + ".pdf"))))
    graphic = os.path.join(output_dir, os.path.basename(str(entry.get("graphic") or (figure_id + ".pdf"))))
    return graphic, sidecar


def _archive_figure(output_dir: str, entry: dict[str, Any]) -> list[str]:
    """Move a figure's graphic(s) and sidecar to attempts/analyst_figures/ (moved, never deleted)."""
    graphic, sidecar = _figure_paths(output_dir, entry)
    stem = os.path.splitext(graphic)[0]
    target = os.path.join(output_dir, ENGINE_FIGURE_ARCHIVE)
    moved: list[str] = []
    for path in (graphic, stem + ".png", sidecar):
        if not os.path.isfile(path):
            continue
        os.makedirs(target, exist_ok=True)
        name = os.path.basename(path)
        destination = os.path.join(target, name)
        counter = 1
        while os.path.exists(destination):
            counter += 1
            destination = os.path.join(target, f"{counter}_{name}")
        shutil.move(path, destination)
        moved.append(name)
    return moved


def _stamp_engine_fingerprint(output_dir: str, entry: dict[str, Any], fingerprint: str) -> None:
    _graphic, sidecar = _figure_paths(output_dir, entry)
    payload = _read_json(sidecar)
    if isinstance(payload, dict):
        payload["engine_fingerprint"] = fingerprint
        with open(sidecar, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)


def _sidecar_recorded(output_dir: str, entry: dict[str, Any]) -> bool:
    figure_id = str(entry.get("id") or "")
    sidecar_path = os.path.join(output_dir, os.path.basename(str(entry.get("sidecar") or sidecar_filename(figure_id + ".pdf"))))
    payload = _read_json(sidecar_path)
    if not isinstance(payload, dict) or payload.get("recorded") is not True:
        return False
    graphic = os.path.join(output_dir, os.path.basename(str(entry.get("graphic") or (figure_id + ".pdf"))))
    return os.path.isfile(graphic)




def _dif_record_facet_ns(dif: dict[str, Any], labels: dict[str, str]) -> dict[str, int]:
    """Per-facet analysed n from the recorded results.measurement_results.P5_dif."""
    missing = {"nan", "na", "missing", "none", ""}
    derived: dict[str, int] = {}
    for group, block in dif.items():
        if not isinstance(block, dict):
            continue
        groups = block.get("groups")
        named: list[int] = []
        if isinstance(groups, dict):
            for key, value in groups.items():
                if str(key).strip().lower() in missing:
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                    continue
                named.append(int(value))
        count: int | None = sum(named) if named else None
        if count is None:
            raw = block.get("n")
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
                count = int(raw)
        if count is None:
            continue
        derived[_readable_feature(group, labels) or str(group)] = count
    return derived


def _sidecar_facet_ns(sidecar: dict[str, Any]) -> dict[str, int]:
    for key in ("facet_ns",):
        value = sidecar.get(key)
        if isinstance(value, dict) and value:
            return {str(label): int(count) for label, count in value.items() if isinstance(count, (int, float))}
    encodings = sidecar.get("encodings_v2")
    if isinstance(encodings, dict):
        value = encodings.get("facet_ns")
        if isinstance(value, dict) and value:
            return {str(label): int(count) for label, count in value.items() if isinstance(count, (int, float))}
    extra = sidecar.get("extra")
    if isinstance(extra, dict):
        value = extra.get("facet_ns")
        if isinstance(value, dict) and value:
            return {str(label): int(count) for label, count in value.items() if isinstance(count, (int, float))}
    return {}




def _repair_recorded_partition_n(
    sidecar_path: str,
    sidecar: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
) -> Optional[str]:
    """Record the results partition n in a recorded figure's sidecar.

    Phase 1i round 1: the paired ROC figure recorded n = 3,463 (the length of a
    row-dropped prediction vector) while the paper's table reports the 3,477
    test partition.  The sidecar records the partition n from the recorded
    results/data_report (never a hardcoded number) and keeps the plotted-row
    count as plotted_n, disclosed in the note, so the reader sees both values.
    """
    partition = str(sidecar.get("partition") or "").strip().lower()
    if partition not in ("test", "test split", "held-out test split", "held out test split"):
        return None
    expected = _partition_n(results, data_report, "test")
    recorded = sidecar.get("n")
    raw_plotted = sidecar.get("plotted_n")
    bad_plotted = _is_plain_number(raw_plotted) and expected is not None and int(raw_plotted) >= int(expected)
    if (
        expected is None
        or not isinstance(recorded, (int, float))
        or isinstance(recorded, bool)
        or int(recorded) <= 0
        or (int(recorded) == int(expected) and not bad_plotted)
    ):
        return None
    exp_int = int(expected)
    rec_int = int(recorded)
    stale_vals = {rec_int}
    if _is_plain_number(raw_plotted):
        stale_vals.add(int(raw_plotted))
    stale_disc_re = re.compile(
        r"\s*The figure is drawn on the [\d,]+ test students [^.]*?out of the [\d,]+-student held-out test split\."
    )
    if rec_int > exp_int or bad_plotted:
        vals = sidecar.get("values")
        bin_sum = 0
        if isinstance(vals, list) and vals and all(isinstance(r, dict) and _is_plain_number(r.get("n")) for r in vals):
            bin_sum = sum(int(r["n"]) for r in vals if int(r["n"]) > 0)
        if 0 < bin_sum < exp_int:
            rec_int = bin_sum
            partition_text = format(exp_int, ",")
            pnums = sidecar.get("printed_numbers")
            if isinstance(pnums, list):
                for item in pnums:
                    if (
                        isinstance(item, dict)
                        and item.get("quantity") == "n"
                        and _is_plain_number(item.get("value"))
                        and int(item["value"]) in stale_vals
                    ):
                        item["value"] = exp_int
                        item["text"] = partition_text
        else:
            sidecar["n"] = exp_int
            sidecar.pop("plotted_n", None)
            partition_text = format(exp_int, ",")
            pnums = sidecar.get("printed_numbers")
            if isinstance(pnums, list):
                for item in pnums:
                    if (
                        isinstance(item, dict)
                        and item.get("quantity") == "n"
                        and _is_plain_number(item.get("value"))
                        and int(item["value"]) in stale_vals
                    ):
                        item["value"] = exp_int
                        item["text"] = partition_text
            sample_n_phrase = re.compile(r"\(n = [\d,]+\)")
            note_clean = stale_disc_re.sub("", str(sidecar.get("note") or "")).strip()
            sidecar["note"] = sample_n_phrase.sub("(n = " + partition_text + ")", note_clean).strip()
            for key in ("caption_plain", "caption"):
                text = sidecar.get(key)
                if isinstance(text, str) and text.strip():
                    cleaned_cap = stale_disc_re.sub("", text).strip()
                    sidecar[key] = sample_n_phrase.sub("(n = " + partition_text + ")", cleaned_cap).strip()
            try:
                with open(sidecar_path, "w", encoding="utf-8") as handle:
                    json.dump(sidecar, handle, indent=2, sort_keys=True, default=str)
                    handle.write("\n")
            except OSError:
                return None
            return (
                "the recorded test-partition figure n exceeded the held-out test split; "
                "normalized n to the test partition (" + partition_text + ")"
            )
    disclosure = (
        "The figure is drawn on the "
        + format(rec_int, ",")
        + " test students with complete model inputs out of the "
        + format(exp_int, ",")
        + "-student held-out test split."
    )
    sidecar["plotted_n"] = rec_int
    sidecar["n"] = exp_int
    partition_text = format(exp_int, ",")
    sample_n_phrase = re.compile(r"\(n = [\d,]+\)")
    note_base = stale_disc_re.sub("", str(sidecar.get("note") or "")).strip()
    note = sample_n_phrase.sub("(n = " + partition_text + ")", note_base).strip()
    sidecar["note"] = (note + " " + disclosure).strip() if note else disclosure
    for key in ("caption_plain", "caption"):
        text = sidecar.get(key)
        if isinstance(text, str) and text.strip():
            cap_base = stale_disc_re.sub("", text).strip()
            sidecar[key] = (
                sample_n_phrase.sub("(n = " + partition_text + ")", cap_base).rstrip()
                + " "
                + disclosure
            )
    try:
        with open(sidecar_path, "w", encoding="utf-8") as handle:
            json.dump(sidecar, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
    except OSError:
        return None
    return (
        "the recorded figure n was a row-dropped prediction count; recorded the "
        "results partition n (" + format(exp_int, ",") + ") and disclosed the "
        "plotted rows (" + format(rec_int, ",") + ")"
    )

#: A drawn value is the record's value when it is within half a unit of the
#: third decimal, or when it was given with two or three decimals and the
#: record rounds to it.
_POLICY_VALUE_TOLERANCE = 5e-4
#: The recorded rule's text prints its thresholds with two decimals.
_RULE_THRESHOLD_TOLERANCE = 5e-3 + 1e-9
_TEST_PARTITIONS = ("test", "test split", "held-out test split", "held out test split")
_THRESHOLD_KEYS = ("threshold", "cut", "split_point")


def _is_plain_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _value_agrees(drawn: Any, recorded: Any) -> bool:
    drawn, recorded = float(drawn), float(recorded)
    if abs(drawn - recorded) <= _POLICY_VALUE_TOLERANCE:
        return True
    return any(
        abs(round(drawn, digits) - drawn) < 1e-12 and abs(round(recorded, digits) - drawn) < 1e-9
        for digits in (2, 3, 4)
    )


def _more_rows_than_the_test_split(
    sidecar: dict[str, Any], results: dict[str, Any], data_report: dict[str, Any]
) -> bool:
    """A sidecar that names the test split and records more rows than it holds."""
    if str(sidecar.get("partition") or "").strip().lower() not in _TEST_PARTITIONS:
        return False
    expected = _partition_n(results, data_report, "test")
    if expected is None:
        return False
    rows = [
        int(sidecar[key]) for key in ("n", "plotted_n") if _is_plain_number(sidecar.get(key))
    ]
    return any(count > int(expected) for count in rows)


def _more_rows_than_the_train_split(
    sidecar: dict[str, Any], results: dict[str, Any], data_report: dict[str, Any]
) -> bool:
    """A sidecar that names the training split and records more rows than it holds."""
    part = str(sidecar.get("partition") or "").strip().lower()
    samp = str(sidecar.get("sample") or "").strip().lower()
    note = str(sidecar.get("note") or "").strip().lower()
    if "train" not in part and "train" not in samp and "sample: training split" not in note:
        return False
    expected = _partition_n(results, data_report, "train")
    if expected is None:
        return False
    rows = [
        int(sidecar[key]) for key in ("n", "plotted_n") if _is_plain_number(sidecar.get(key))
    ]
    return any(count > int(expected) for count in rows)


def _names_analytic_sample_with_trimmed_n(
    sidecar: dict[str, Any], results: dict[str, Any], data_report: dict[str, Any]
) -> bool:
    """A sidecar that calls an overlap-trimmed evaluation n the analytic sample."""
    samp = str(sidecar.get("sample") or "").strip().lower()
    note = str(sidecar.get("note") or "").strip().lower()
    if samp != "analytic sample" and "sample: analytic sample" not in note:
        return False
    true_analytic = _true_pretrim_analytic_n(results, data_report)
    if true_analytic is None or not _is_plain_number(sidecar.get("n")):
        return False
    return 0 < int(sidecar["n"]) < int(true_analytic)


def _policy_row_kind(label: Any) -> str | None:
    """Which of the record's policy values a drawn row is, by its label's words."""
    text = " ".join(str(label or "").lower().replace("-", " ").split())
    if "gain" in text:
        return "value gain"
    if "constant" in text:
        return "best constant"
    if "learned" in text:
        return "learned rule"
    if "treat" in text and ("none" in text or "no one" in text or "nobody" in text):
        return "treat none"
    if "treat" in text and ("all" in text or "everyone" in text):
        return "treat all"
    return None


def _policy_values_disagreement(
    sidecar: dict[str, Any], results: dict[str, Any], data_report: dict[str, Any]
) -> str | None:
    """Why a recorded policy-values figure is not a figure of the record, or None.

    The fix trial (2026-11-11). The Analyst's own plot call can draw another
    fit than the one it recorded: round 93's x1mtheff_itr figure showed .79,
    .79 and .76 where results.estimates.M7, which the text and the tables
    print, holds .777, .779 and .748; it drew the value gain's interval beside
    the learned rule's point; and it named the held-out test split with more
    rows than that split holds.

    Each drawn row is matched to the record by its label's words and compared
    with the record: the learned rule, treat all, treat none, the best constant
    rule (the larger of the two constants) and the value gain with its
    interval. A row the record has no value for is not judged. Every row the
    host's own builder draws agrees by construction, so a rebuilt figure is
    never rebuilt again.
    """
    estimates = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    m7 = estimates.get("M7") if isinstance(estimates.get("M7"), dict) else {}
    treat_all, treat_none = m7.get("value_treat_all"), m7.get("value_treat_none")
    constants = [value for value in (treat_all, treat_none) if _is_plain_number(value)]
    record = {
        "learned rule": m7.get("policy_value"),
        "treat all": treat_all,
        "treat none": treat_none,
        "best constant": max(constants) if constants else None,
        "value gain": m7.get("value_gain_vs_best_constant"),
    }
    if not any(_is_plain_number(value) for value in record.values()):
        return None  # nothing recorded to compare with (and nothing to rebuild from)
    gain_ci = (m7.get("gain_ci_lower"), m7.get("gain_ci_upper"))
    problems: list[str] = []
    rows = sidecar.get("values")
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        estimate = next(
            (row.get(key) for key in ("estimate", "value", "policy_value")
             if _is_plain_number(row.get(key))),
            None,
        )
        if estimate is None:
            continue
        kind = _policy_row_kind(row.get("label"))
        recorded = record.get(kind) if kind else None
        if _is_plain_number(recorded) and not _value_agrees(estimate, recorded):
            problems.append("the " + str(kind) + " value")
        lower, upper = row.get("ci_lower"), row.get("ci_upper")
        if not (_is_plain_number(lower) and _is_plain_number(upper)):
            continue
        if kind == "value gain":
            if all(_is_plain_number(bound) for bound in gain_ci) and not (
                _value_agrees(lower, gain_ci[0]) and _value_agrees(upper, gain_ci[1])
            ):
                problems.append("the value gain's interval")
        elif not (
            float(lower) - _POLICY_VALUE_TOLERANCE
            <= float(estimate)
            <= float(upper) + _POLICY_VALUE_TOLERANCE
        ):
            problems.append(
                "an interval that does not hold its own point ("
                + str(kind or row.get("label") or "a row").lower() + ")"
            )
    if _more_rows_than_the_test_split(sidecar, results, data_report):
        problems.append("more rows than the test split it names")
    if _more_rows_than_the_train_split(sidecar, results, data_report):
        problems.append("more rows than the training split it names")
    if _names_analytic_sample_with_trimmed_n(sidecar, results, data_report):
        problems.append("names the analytic sample with an overlap-trimmed evaluation n")
    audit = sidecar.get("collision_audit")
    if isinstance(audit, dict) and audit.get("collisions"):
        problems.append("label collision in recorded policy_values_plot")
    if not problems:
        return None
    return (
        "the recorded policy-values figure disagrees with the record ("
        + "; ".join(dict.fromkeys(problems))
        + "); rebuilt from results.estimates.M7"
    )


def _rule_splits(node: Any) -> Any:
    """A rule's shape and thresholds, without its wording: (threshold, left, right) or "leaf"."""
    if not isinstance(node, dict) or node.get("leaf"):
        return "leaf"
    threshold = next((node.get(key) for key in _THRESHOLD_KEYS if key in node), None)
    if threshold is None and "left" not in node and "right" not in node:
        return "leaf"
    return (
        round(float(threshold), 6) if _is_plain_number(threshold) else None,
        _rule_splits(node.get("left")),
        _rule_splits(node.get("right")),
    )


def _same_splits(first: Any, second: Any) -> bool:
    if first == "leaf" or second == "leaf":
        return first == second
    if first[0] is None or second[0] is None:
        return False
    return (
        abs(first[0] - second[0]) <= _RULE_THRESHOLD_TOLERANCE
        and _same_splits(first[1], second[1])
        and _same_splits(first[2], second[2])
    )


def _policy_tree_disagreement(
    sidecar: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    helpers: Any,
) -> str | None:
    """Why a recorded rule figure is not a figure of the recorded rule, or None.

    The fix trial (2026-11-11). Round 93's x1mtheff_itr figure drew a rule that
    splits on socioeconomic status at -0.37; results.estimates.M6.policy_rule_text,
    which the text describes, splits on the mathematics score at 30.23. Only
    the splits are compared (their shape and thresholds), not the wording of a
    label or an action, so a figure with the record's cuts on other features
    or with its two actions exchanged is not caught here. A record that says no
    rule was learned is a single leaf. Any other rule text that cannot be
    parsed gives no verdict: the host cannot redraw it either.
    """
    estimates = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    m6 = estimates.get("M6") if isinstance(estimates.get("M6"), dict) else {}
    text = m6.get("policy_rule_text")
    drawn = sidecar.get("values")
    if not isinstance(text, str) or not text.strip() or not isinstance(drawn, dict):
        return None
    covariates = m6.get("rule_covariates_used")
    feature_labels: dict[str, str] = {}
    for code in covariates if isinstance(covariates, (list, tuple)) else []:
        base = str(code).split("_", 1)[0]
        label = _readable_feature(base, labels)
        if label:
            feature_labels[base] = label
            feature_labels[str(code)] = label
    try:
        recorded: Any = helpers.policy_rule_from_text(text, feature_labels=feature_labels)
    except Exception:  # noqa: BLE001 - see the docstring
        if not _NO_MEANINGFUL_RULE_TEXT.search(text):
            return None
        recorded = {"leaf": True}
    problems: list[str] = []
    if not _same_splits(_rule_splits(drawn), _rule_splits(recorded)):
        problems.append("it draws other splits than the recorded rule")
    if _more_rows_than_the_test_split(sidecar, results, data_report):
        problems.append("more rows than the test split it names")
    if _more_rows_than_the_train_split(sidecar, results, data_report):
        problems.append("more rows than the training split it names")
    if _names_analytic_sample_with_trimmed_n(sidecar, results, data_report):
        problems.append("names the analytic sample with an overlap-trimmed evaluation n")
    note_low = str(sidecar.get("note") or "").lower()
    if "m6 failed" in note_low or "'no meaningful targeting rule" in note_low:
        problems.append("raw status token in figure note")
    if not problems:
        return None
    return (
        "the recorded rule figure disagrees with the record ("
        + "; ".join(problems)
        + "); rebuilt from results.estimates.M6.policy_rule_text"
    )


def _flow_evaluated_n(results: dict[str, Any], method: str) -> int | None:
    """The flow record's evaluation n, for a rebuild whose method records none.

    The host's builders print the method's own n and fall back to the analytic
    n. When the method records no n, the pipeline's flow record says how many
    rows the rule and its value were computed on (after trimming), and that is
    the n the paper's flow sentence states. None when the method has its own n
    or the flow record has none.
    """
    estimates = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    block = estimates.get(method) if isinstance(estimates.get(method), dict) else {}
    keys = ("n", "evaluation_n", "n_eval") if method == "M7" else ("n",)
    if any(_is_plain_number(block.get(key)) and block.get(key) > 0 for key in keys):
        return None
    flow = results.get("participant_flow")
    stages = flow.get("stages") if isinstance(flow, dict) else None
    evaluated = stages.get("evaluated") if isinstance(stages, dict) else None
    count = evaluated.get("n") if isinstance(evaluated, dict) else None
    # The fix trial (2026-11-13, after run 10): the evaluated stage can hold
    # the policy-value evaluation's own rows where they are not the trimmed
    # analysis sample (src.participant_flow). Those are the evaluation's
    # rows, not the rule's: for the rule figure the n is then what the stage
    # held before, the trimmed analysis sample's (the stage before it when no
    # trimming is recorded).
    if method == "M6" and isinstance(evaluated, dict):
        from src.participant_flow import POLICY_VALUE_ROWS_KIND

        if evaluated.get("kind") == POLICY_VALUE_ROWS_KIND:
            count = None
            for name in ("trimmed", "covariates_complete"):
                stage = stages.get(name) if isinstance(stages, dict) else None
                held = stage.get("n") if isinstance(stage, dict) else None
                if _is_plain_number(held) and float(held) == int(held):
                    count = held
                    break
    if _is_plain_number(count) and count > 0 and float(count) == int(count):
        return int(count)
    return None


def _keep_a_copy_of_the_recorded_figure(
    output_dir: str, entry: dict[str, Any]
) -> list[tuple[str, str]]:
    """Copy a figure's graphic(s) and sidecar to attempts/analyst_figures/ before a rebuild.

    Returns (original path, copy path) pairs, so a rebuild that fails can put
    the recorded figure back and leave no copy behind.
    """
    graphic, sidecar = _figure_paths(output_dir, entry)
    stem = os.path.splitext(graphic)[0]
    target = os.path.join(output_dir, ENGINE_FIGURE_ARCHIVE)
    copied: list[tuple[str, str]] = []
    for path in (graphic, stem + ".png", sidecar):
        if not os.path.isfile(path):
            continue
        os.makedirs(target, exist_ok=True)
        name = os.path.basename(path)
        destination = os.path.join(target, name)
        counter = 1
        while os.path.exists(destination):
            counter += 1
            destination = os.path.join(target, f"{counter}_{name}")
        shutil.copy2(path, destination)
        copied.append((path, destination))
    return copied


def _put_the_recorded_figure_back(copied: list[tuple[str, str]]) -> None:
    """After a rebuild that failed: the recorded files as they were, and no copy left."""
    for original, copy in copied:
        try:
            shutil.copy2(copy, original)
            os.remove(copy)
        except OSError:
            continue
    for _original, copy in copied[:1]:
        folder = os.path.dirname(copy)
        try:
            if os.path.isdir(folder) and not os.listdir(folder):
                os.rmdir(folder)
        except OSError:
            pass


def _kwargs_for_run(
    helper_name: str,
    kwargs: dict[str, Any],
    dataset_name: Any,
) -> dict[str, Any]:
    """Adjust fallback plot kwargs for a generated run without reading a registry."""
    if helper_name == "policy_values_plot" and isinstance(kwargs.get("x_label"), str):
        kwargs["x_label"] = dataset_texts.substitute_fixed(
            "figure-label:policy_values_plot",
            kwargs["x_label"],
            dataset_name,
        )
    return kwargs


def _norm_model_token(name: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def _all_models_lookup(results: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    all_models = results.get("all_models")
    if not isinstance(all_models, dict) or not all_models:
        return {}
    lookup: dict[str, tuple[str, dict[str, Any]]] = {}
    for raw_key, block in all_models.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            continue
        row = block if isinstance(block, dict) else {}
        for variant in (raw_key, _display_model_name(raw_key)):
            norm = _norm_model_token(variant)
            if norm:
                lookup[norm] = (raw_key, row)
    return lookup


def _curves_from_sidecar_for_all_models(
    sidecar: dict[str, Any], results: dict[str, Any]
) -> list[dict[str, Any]]:
    lookup = _all_models_lookup(results)
    if not lookup:
        return []
    values = sidecar.get("values")
    raw_curves = values.get("curves") if isinstance(values, dict) else None
    out: list[dict[str, Any]] = []
    seen_norms: set[str] = set()
    items: list[tuple[str, Any]] = []
    if isinstance(raw_curves, dict):
        items = [(str(k), v) for k, v in raw_curves.items()]
    elif isinstance(raw_curves, list):
        items = [
            (str(c.get("name") or c.get("model") or ""), c)
            for c in raw_curves
            if isinstance(c, dict)
        ]
    for disp_name, c_obj in items:
        norm = _norm_model_token(disp_name)
        if not norm or norm not in lookup or norm in seen_norms or not isinstance(c_obj, dict):
            continue
        raw_key, m_row = lookup[norm]
        roc_b = c_obj.get("roc") if isinstance(c_obj.get("roc"), dict) else c_obj
        pr_b = c_obj.get("pr") if isinstance(c_obj.get("pr"), dict) else c_obj
        fpr = roc_b.get("fpr")
        tpr = roc_b.get("tpr")
        precision = pr_b.get("precision")
        recall = pr_b.get("recall")
        auc_val = m_row.get("auc") if _is_plain_number(m_row.get("auc")) else c_obj.get("auc")
        if not (
            isinstance(fpr, list)
            and isinstance(tpr, list)
            and isinstance(precision, list)
            and isinstance(recall, list)
            and _is_plain_number(auc_val)
        ):
            continue
        seen_norms.add(norm)
        pr_auc_val = (
            float(m_row["pr_auc"])
            if _is_plain_number(m_row.get("pr_auc"))
            else (float(c_obj["pr_auc"]) if _is_plain_number(c_obj.get("pr_auc")) else None)
        )
        out.append(
            {
                "name": _display_model_name(raw_key) or disp_name,
                "fpr": fpr,
                "tpr": tpr,
                "auc": float(auc_val),
                "auc_ci_lower": m_row.get("auc_ci_lower"),
                "auc_ci_upper": m_row.get("auc_ci_upper"),
                "precision": precision,
                "recall": recall,
                "pr_auc": pr_auc_val,
                "pr_auc_ci_lower": m_row.get("pr_auc_ci_lower"),
                "pr_auc_ci_upper": m_row.get("pr_auc_ci_upper"),
            }
        )
    out.sort(key=lambda item: float(item["auc"]), reverse=True)
    return out


def _repair_recorded_figure(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
    output_dir: str,
    dataset_name: Any = None,
) -> str | None:
    """Rebuild a recorded figure whose sidecar records a defect the fallback fixes.

    Phase 1i round 1: the Analyst-generated DIF figure recorded the analytic n
    for both facets and the SHAP attribution figure did not disclose its
    subsample; both are rebuildable from results.json before the Writer reads
    the captions.  Returns the repair reason, or None when the recorded figure
    is fine or its rebuild data is absent.
    """
    figure_id = str(entry.get("id") or "")
    sidecar_path = os.path.join(
        output_dir,
        os.path.basename(str(entry.get("sidecar") or sidecar_filename(figure_id + ".pdf"))),
    )
    sidecar = _read_json(sidecar_path)
    if not isinstance(sidecar, dict):
        return None
    helper_name = str(entry.get("helper") or "")
    builder = FALLBACK_BUILDERS.get(helper_name)
    if builder is None:
        return None
    helpers = _load_plot_helpers()
    reason: str | None = None
    overrides: dict[str, Any] = {}
    prebuilt: tuple[Any, dict[str, Any]] | None = None
    keep_copy = False
    if helper_name == "dif_dotplot":
        dif = _measurement(results).get("P5_dif")
        if not isinstance(dif, dict) or not dif:
            return None
        derived = _dif_record_facet_ns(dif, labels)
        if not derived:
            return None
        recorded_ns = _sidecar_facet_ns(sidecar)
        recorded_n = sidecar.get("n")
        raw_label = any(
            helpers.looks_like_raw_code(str(label))
            for label in (sidecar.get("tick_labels") or [])
        )
        n_wrong = (
            isinstance(recorded_n, (int, float))
            and not isinstance(recorded_n, bool)
            and int(recorded_n) not in set(derived.values())
        )
        if raw_label or recorded_ns != derived or n_wrong:
            reason = (
                "the recorded DIF figure's n/item labels disagree with the recorded "
                "P5_dif analyses; rebuilt from results.measurement_results.P5_dif"
            )
    elif helper_name == "attribution_plot":
        features = results.get("top_features")
        if not isinstance(features, list) or not features:
            return None
        partition_n = _partition_n(results, data_report, "test")
        recorded_n = sidecar.get("n")
        if partition_n is None or not isinstance(recorded_n, (int, float)) or isinstance(recorded_n, bool):
            return None
        if not (0 < int(recorded_n) < int(partition_n)):
            return None  # a full-sample attribution has nothing to disclose
        note = str(sidecar.get("note") or "")
        if (
            int(sidecar.get("partition_n") or 0) == int(partition_n)
            and "random subsample" in note
        ):
            return None
        reason = (
            "the recorded attribution figure does not disclose its "
            + format(int(recorded_n), ",")
            + "-row subsample of the "
            + format(int(partition_n), ",")
            + "-row test partition; rebuilt with the recorded n and the partition n"
        )
        overrides = {"n": int(recorded_n), "partition_n": int(partition_n)}
    elif helper_name == "love_plot":
        audit = sidecar.get("collision_audit")
        collisions = audit.get("collisions") if isinstance(audit, dict) else None
        if not collisions:
            return None
        reason = (
            "the recorded love figure's collision audit is not empty; rebuilt with "
            "the wrapped-label love plot"
        )
    elif helper_name == "roc_pr_plot":
        # The recorded ROC figure may leave out results.best_model (round-1
        # paired: the five-model call failed on the old cap and the retry drew
        # the four single models only) or retain an unrecorded failed 5th curve
        # absent from results.all_models (round-5 ho_pred).
        try:
            recorded_curves, _derived, _single = _curves_from_results(results)
        except _FallbackUnavailable:
            recorded_curves = None
        best_model = results.get("best_model")
        wanted = _display_model_name(best_model).lower() if isinstance(best_model, str) and best_model else ""
        recorded_models = {str(name).lower() for name in (sidecar.get("models") or [])}
        missing_selected = bool(wanted) and wanted not in recorded_models
        allowed_lookup = _all_models_lookup(results)
        extra_unrecorded = [
            str(name)
            for name in (sidecar.get("models") or [])
            if isinstance(name, str)
            and _norm_model_token(name)
            and bool(allowed_lookup)
            and _norm_model_token(name) not in allowed_lookup
        ]
        if extra_unrecorded:
            filtered_curves: list[dict[str, Any]] = []
            if recorded_curves:
                filtered_curves = [
                    c
                    for c in recorded_curves
                    if _norm_model_token(c.get("name")) in allowed_lookup
                ]
            if len(filtered_curves) < len({v[0] for v in allowed_lookup.values()}):
                sidecar_filtered = _curves_from_sidecar_for_all_models(sidecar, results)
                if len(sidecar_filtered) >= len(filtered_curves):
                    filtered_curves = sidecar_filtered
            base_rate = _base_rate_from_results(results)
            if base_rate is None and _is_plain_number(sidecar.get("base_rate")):
                base_rate = float(sidecar["base_rate"])
            if filtered_curves and base_rate is not None:
                partition = str(sidecar.get("partition") or "test")
                partition_n = _partition_n(results, data_report, partition)
                n_rows = (
                    int(partition_n)
                    if partition_n is not None
                    else (
                        int(sidecar["n"])
                        if _is_plain_number(sidecar.get("n"))
                        else _analysis_n(results, data_report)
                    )
                )
                primary_model = (
                    _display_model_name(best_model)
                    if isinstance(best_model, str) and best_model
                    else None
                )
                model_name = (
                    _display_model_name(filtered_curves[0]["name"])
                    if len(filtered_curves) == 1
                    else "candidate classifiers"
                )
                metadata = _common_metadata(
                    entry,
                    results,
                    data_report,
                    family,
                    model=model_name,
                    sample="held-out test split",
                    partition=partition,
                )
                metadata["n"] = n_rows
                roc_kwargs: dict[str, Any] = dict(
                    curves=filtered_curves,
                    out_dir=None,
                    base_rate=base_rate,
                    primary_model=primary_model,
                    title=entry.get("title"),
                    **metadata,
                )
                prebuilt = (helpers.roc_pr_plot, roc_kwargs)
                keep_copy = True
                reason = (
                    "the recorded ROC/PR figure drew unrecorded model(s) ("
                    + ", ".join(extra_unrecorded)
                    + ") absent from results.all_models; rebuilt with the recorded models"
                )
        elif recorded_curves and missing_selected:
            reason = (
                "the recorded ROC figure does not draw results.best_model; rebuilt from "
                "the recorded ROC/PR curves"
            )
    elif helper_name in ("policy_values_plot", "policy_tree_plot"):
        # The fix trial (2026-11-11): a treatment-rule figure must be a figure
        # of the record the text and the tables print. A comparison that fails
        # gives no verdict; it never takes the display step down.
        try:
            if helper_name == "policy_values_plot":
                reason = _policy_values_disagreement(sidecar, results, data_report)
            else:
                reason = _policy_tree_disagreement(sidecar, results, data_report, labels, helpers)
        except Exception:  # noqa: BLE001
            reason = None
        keep_copy = reason is not None
        if reason is not None:
            flow_n = _flow_evaluated_n(results, "M7" if helper_name == "policy_values_plot" else "M6")
            if flow_n is not None:
                overrides = {"n": flow_n}
    # Any other recorded figure still gets the partition-n consistency repair
    # (the round-1 ho_pred calibration sidecar recorded the analytic n where the
    # test partition n belongs); returns None when no correction applies.
    if reason is None:
        return _repair_recorded_partition_n(sidecar_path, sidecar, results, data_report)
    copied: list[tuple[str, str]] = []
    try:
        helper, kwargs = (
            prebuilt
            if prebuilt is not None
            else builder(entry, results, data_report, labels, family)
        )
        kwargs = _kwargs_for_run(helper_name, kwargs, dataset_name)
        kwargs["out_dir"] = output_dir
        kwargs.update(overrides)
        if keep_copy:
            # The Analyst's figure is evidence of what it drew: kept, not lost.
            copied = _keep_a_copy_of_the_recorded_figure(output_dir, entry)
        helper(**kwargs)
    except Exception:  # noqa: BLE001 - a repair that cannot rebuild is reported as absent data
        # A rebuild that failed part-way must not leave half a figure: the
        # recorded files go back as they were, and their copies are removed.
        _put_the_recorded_figure_back(copied)
        return None
    return reason

def generate_missing_displays(
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    output_dir: str,
) -> list[dict[str, Any]]:
    """Generate required figures from results.json when the Analyst did not.

    This is the host-side safety net for required_display_missing: a cell must
    not block because a plot call was forgotten. Every figure is produced by the
    same src/plot_helpers.py used inside the sandbox and writes the same
    recorded sidecar, so figure_metadata_missing and the PDF checks see an
    ordinary figure. A display is only generated when the results/artifacts
    actually hold its data; otherwise the returned reason says exactly what is
    missing and nothing is written (no fabrication).

    Returns one record per required figure display, in plan order:
    {"id": display id, "generated": bool, "reason": str}
    """
    spec = spec if isinstance(spec, dict) else {}
    results = results if isinstance(results, dict) else {}
    dataset_name = spec.get("dataset")
    output_dir = str(output_dir)
    if not os.path.isdir(output_dir):
        return []
    try:
        from .itr_contract import contract_not_estimable
    except ImportError:  # pragma: no cover - flat import path for scripts
        try:
            from itr_contract import contract_not_estimable  # type: ignore[no-redef]
        except ImportError:
            contract_not_estimable = None  # type: ignore[assignment]
    recorded_not_estimable = (
        contract_not_estimable(results) if callable(contract_not_estimable) else {}
    )
    data_report = _read_data_report(output_dir)
    labels = _registry_labels(output_dir, data_report)
    family = spec_family(spec)
    outcomes: list[dict[str, Any]] = []
    optional_ids = {
        str(entry.get("id")) for entry in required_displays_for(spec)
        if entry.get("kind") == "figure" and not bool(entry.get("required", True))
    }
    for entry in required_displays_for(spec):
        if entry.get("kind") != "figure":
            continue
        display_id = entry["id"]
        if display_id in recorded_not_estimable:
            archived_ne = _archive_figure(output_dir, entry)
            ne_reason = (
                "recorded not estimable: "
                + str(recorded_not_estimable[display_id])
                + "; the display is not placed"
            )
            if archived_ne:
                ne_reason += (
                    "; stale figure artifact(s) moved to " + ENGINE_FIGURE_ARCHIVE
                )
            outcomes.append(
                {
                    "id": display_id,
                    "generated": False,
                    "reason": ne_reason,
                }
            )
            continue
        fingerprint = _engine_fingerprint_for(entry, results)
        # Optional appendix figures are built only when the engine owns their
        # data (the Analyst is told not to draw those); a failure is recorded,
        # and never blocks (required_display_status reads the plan, not this).
        if not bool(entry.get("required", True)) and fingerprint is None:
            continue
        # Batch 49 (49.1): a gated optional display is not built, before the
        # recorded-sidecar short-circuit, and nothing is drawn in its place. A
        # recorded copy drawn from this run's engine record is left as it is;
        # any other recorded copy (one the Analyst drew) is moved to
        # attempts/analyst_figures, as b116 moved it before redrawing, so the
        # assembler never places it (after the diff review, should 1).
        gated = display_build_gate(entry)
        if gated is not None:
            reason = gated
            if fingerprint is not None and _sidecar_recorded(output_dir, entry):
                recorded_copy = _read_json(_figure_paths(output_dir, entry)[1])
                if not (
                    isinstance(recorded_copy, dict)
                    and recorded_copy.get("engine_fingerprint") == fingerprint
                ) and _archive_figure(output_dir, entry):
                    reason += (
                        "; the figure in the folder, not drawn from this run's engine "
                        "record, was moved to " + ENGINE_FIGURE_ARCHIVE
                    )
            outcomes.append({"id": display_id, "generated": False, "reason": reason})
            continue
        archived: list[str] = []
        if fingerprint is not None and _sidecar_recorded(output_dir, entry):
            sidecar = _read_json(_figure_paths(output_dir, entry)[1])
            if isinstance(sidecar, dict) and sidecar.get("engine_fingerprint") == fingerprint:
                outcomes.append({"id": display_id, "generated": False, "reason": "present (drawn from the engine record)"})
                continue
            archived = _archive_figure(output_dir, entry)
        elif _sidecar_recorded(output_dir, entry):
            repair_reason = _repair_recorded_figure(
                entry, results, data_report, labels, family, output_dir,
                dataset_name=dataset_name,
            )
            if repair_reason:
                outcomes.append({"id": display_id, "generated": True, "reason": repair_reason})
            else:
                outcomes.append({"id": display_id, "generated": False, "reason": "present (recorded sidecar and PDF exist)"})
            continue
        helper_name = str(entry.get("helper") or "")
        if helper_name in FALLBACK_UNSUPPORTED:
            outcomes.append(
                {"id": display_id, "generated": False, "reason": FALLBACK_UNSUPPORTED[helper_name]}
            )
            continue
        builder = FALLBACK_BUILDERS.get(helper_name)
        if builder is None:
            outcomes.append(
                {
                    "id": display_id,
                    "generated": False,
                    "reason": f"no host-side fallback is implemented for helper {helper_name or '(none)'!r}",
                }
            )
            continue
        try:
            helper, kwargs = builder(entry, results, data_report, labels, family)
            kwargs = _kwargs_for_run(helper_name, kwargs, dataset_name)
            kwargs["out_dir"] = output_dir
            helper(**kwargs)
            if fingerprint is not None:
                _stamp_engine_fingerprint(output_dir, entry, fingerprint)
        except _FallbackUnavailable as exc:
            outcomes.append({"id": display_id, "generated": False, "reason": str(exc)})
            continue
        except Exception as exc:  # noqa: BLE001 - the fallback must never take finalize down
            outcomes.append(
                {"id": display_id, "generated": False, "reason": f"{type(exc).__name__}: {exc}"}
            )
            continue
        if fingerprint is not None:
            reason = "drawn from the analysis engine's record" + (
                " (the Analyst's version moved to " + ENGINE_FIGURE_ARCHIVE + ")" if archived else ""
            )
        else:
            reason = "generated from results.json by the host-side fallback"
        outcomes.append({"id": display_id, "generated": True, "reason": reason})
    return [
        dict(outcome, required=False) if outcome["id"] in optional_ids else outcome
        for outcome in outcomes
    ]



# ---------------------------------------------------------------------------
# Fallback extensions: displays whose data the Analyst now records as numbers
# (results.test_predictions, results.roc_curves, results.calibration.bins,
# results.propensity_scores). Derived values are computed deterministically from
# the recorded arrays; the caption note says so.
# ---------------------------------------------------------------------------


def _predictions_payload(results: dict[str, Any]) -> Optional[dict[str, Any]]:
    import numpy as np

    payload = results.get("test_predictions")
    if not isinstance(payload, dict):
        return None
    try:
        y_true = np.asarray(list(payload.get("y_true") or ()), dtype=float)
        y_prob = np.asarray(list(payload.get("y_prob") or ()), dtype=float)
    except (TypeError, ValueError):
        return None
    if y_true.size < 50 or y_true.size != y_prob.size:
        return None
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_prob))):
        return None
    if not set(np.unique(y_true).tolist()) <= {0.0, 1.0}:
        return None
    if y_true.min() == y_true.max():
        return None
    model = payload.get("model") or results.get("best_single_model") or results.get("best_model")
    return {
        "y_true": y_true,
        "y_prob": y_prob,
        "model": model if isinstance(model, str) else "",
        "partition": str(payload.get("partition") or "test"),
    }


def _binary_curve_statistics(
    y_true: Any, y_prob: Any
) -> dict[str, Any]:
    import numpy as np

    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    order = np.argsort(-y_prob, kind="mergesort")
    labels = y_true[order]
    scores = y_prob[order]
    positives = float(labels.sum())
    negatives = float(labels.size - positives)
    if positives <= 0 or negatives <= 0:
        raise _FallbackUnavailable("the recorded predictions hold only one outcome class")
    # Phase 1j WP5: one curve point per distinct score. Tied students enter at
    # one threshold, so a tie counts one half and the trapezoid equals the rank
    # AUC the metric table reports (paired r1: .820470; one point per student in
    # file order gave .819947).
    distinct = np.r_[np.diff(scores) != 0, True]
    true_positive = np.cumsum(labels)[distinct]
    false_positive = np.cumsum(1.0 - labels)[distinct]
    tpr = np.concatenate(([0.0], true_positive / positives))
    fpr = np.concatenate(([0.0], false_positive / negatives))
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    auc = float(trapezoid(tpr, fpr))
    recall = np.concatenate(([0.0], true_positive / positives))
    denominator = true_positive + false_positive
    precision = np.concatenate(
        ([1.0], np.divide(true_positive, denominator, out=np.ones_like(true_positive), where=denominator > 0))
    )
    pr_auc = float(np.sum(np.diff(recall) * precision[1:]))
    return {
        "fpr": [float(value) for value in fpr],
        "tpr": [float(value) for value in tpr],
        "auc": auc,
        "recall": [float(value) for value in recall],
        "precision": [float(value) for value in precision],
        "pr_auc": pr_auc,
    }


def _table_auc_ci(results: dict[str, Any], model: Any, auc: float) -> tuple[float | None, float | None]:
    """The metric table's CI for this model, when its AUC is the one these predictions give.

    Phase 1j WP5: the figure's interval is the table's interval, not a second
    bootstrap with other settings, whenever the table's AUC is reproduced from
    the stored predictions (to 1e-6); otherwise None and the caller resamples.
    """
    models = results.get("all_models")
    row = models.get(str(model)) if isinstance(models, dict) and model else None
    if not isinstance(row, dict):
        return None, None
    recorded = row.get("auc") if isinstance(row.get("auc"), (int, float)) else row.get("roc_auc")
    lower, upper = row.get("auc_ci_lower"), row.get("auc_ci_upper")
    if not isinstance(recorded, (int, float)) or abs(float(recorded) - float(auc)) > 1e-6:
        return None, None
    if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
        return None, None
    return float(lower), float(upper)


def _bootstrap_auc_ci(y_true: Any, y_prob: Any, *, n_boot: int = 200, seed: int = 42) -> tuple[Optional[float], Optional[float]]:
    import numpy as np

    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    aucs: list[float] = []
    for _ in range(n_boot):
        index = rng.randint(0, y_true.size, y_true.size)
        sampled = y_true[index]
        if sampled.min() == sampled.max():
            continue
        try:
            aucs.append(float(_binary_curve_statistics(sampled, y_prob[index])["auc"]))
        except _FallbackUnavailable:
            continue
    if len(aucs) < 50:
        return None, None
    low, high = np.percentile(np.asarray(aucs), [2.5, 97.5])
    return float(low), float(high)


def _curves_from_results(results: dict[str, Any]) -> tuple[list[dict[str, Any]], bool, Optional[str]]:
    """(curves, derived, model_or_none) from the per-model predictions or the recorded arrays.

    Round four (2026-11-07 Part 6): when every model's test predictions are
    recorded, the one calculator (src.prediction_curves) produces every model's
    curve together with its AUC and 95% CI, and the figure uses that -- the same
    output the metric table prints. Without the per-model record the behaviour
    is unchanged: the Analyst's roc_curves are preferred, then the round-1
    single-model test_predictions record.
    """
    curves, derived, model, _interval = _curves_and_interval(results)
    return curves, derived, model


def _curves_and_interval(
    results: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool, Optional[str], Optional[str]]:
    """_curves_from_results, with where the curves' AUC interval comes from.

    Batch 49 (49.2): the fourth value is "bootstrap" when the interval the
    figure prints is a 95% percentile bootstrap over 200 resamples (seed 42)
    of the recorded predictions (the per-model calculator; the single-model
    path when the metric table's interval is not taken), "table" when it is
    the metric table's interval (_table_auc_ci), and None when no interval is
    computed here (the Analyst's roc_curves; no bootstrap interval). The ROC
    note names the bootstrap only when it is the interval printed.
    """
    from src import prediction_curves as prediction_curves_mod

    computed = prediction_curves_mod.per_model_curves(results)
    if computed:
        computed_curves: list[dict[str, Any]] = []
        for entry in computed.values():
            computed_curves.append({
                "name": entry["name"],
                "fpr": entry["fpr"],
                "tpr": entry["tpr"],
                "auc": entry["auc"],
                "auc_ci_lower": entry["auc_ci_lower"],
                "auc_ci_upper": entry["auc_ci_upper"],
                "precision": entry["precision"],
                "recall": entry["recall"],
                "pr_auc": entry["pr_auc"],
                "pr_auc_ci_lower": None,
                "pr_auc_ci_upper": None,
            })
        computed_curves.sort(key=lambda item: item["auc"], reverse=True)
        bootstrapped = any(
            item["auc_ci_lower"] is not None and item["auc_ci_upper"] is not None
            for item in computed_curves
        )
        return computed_curves, True, None, ("bootstrap" if bootstrapped else None)
    payload = results.get("roc_curves")
    curves: list[dict[str, Any]] = []
    if isinstance(payload, dict) and payload:
        for name, entry in payload.items():
            if not isinstance(entry, dict):
                continue
            fpr, tpr = entry.get("fpr"), entry.get("tpr")
            precision, recall = entry.get("precision"), entry.get("recall")
            auc = entry.get("auc")
            if not (
                isinstance(fpr, list) and isinstance(tpr, list) and isinstance(auc, (int, float))
                and isinstance(precision, list) and isinstance(recall, list)
            ):
                continue
            curves.append(
                {
                    "name": str(name),
                    "fpr": fpr,
                    "tpr": tpr,
                    "auc": float(auc),
                    "auc_ci_lower": entry.get("auc_ci_lower"),
                    "auc_ci_upper": entry.get("auc_ci_upper"),
                    "precision": precision,
                    "recall": recall,
                    "pr_auc": entry.get("pr_auc"),
                    "pr_auc_ci_lower": entry.get("pr_auc_ci_lower"),
                    "pr_auc_ci_upper": entry.get("pr_auc_ci_upper"),
                }
            )
    if curves:
        curves.sort(key=lambda item: item["auc"], reverse=True)
        return curves, False, None, None
    predictions = _predictions_payload(results)
    if predictions is None:
        raise _FallbackUnavailable(
            "neither the ROC/PR curves nor the test-set predictions are recorded "
            "by the analysis"
        )
    stats = _binary_curve_statistics(predictions["y_true"], predictions["y_prob"])
    low, high = _table_auc_ci(results, predictions["model"], stats["auc"])
    interval = "table" if low is not None and high is not None else None
    if low is None or high is None:
        low, high = _bootstrap_auc_ci(predictions["y_true"], predictions["y_prob"])
        interval = "bootstrap" if low is not None and high is not None else None
    curve = dict(stats)
    curve.update(
        {
            "name": predictions["model"] or "the fitted model",
            "auc_ci_lower": low,
            "auc_ci_upper": high,
            "pr_auc_ci_lower": None,
            "pr_auc_ci_upper": None,
        }
    )
    return [curve], True, predictions["model"] or None, interval


def _note_sample_text(partition: Any, helpers: Any) -> str:
    """The sample a figure note names for a split partition (batch 49, 49.2).

    The test split reads "held-out test split" whatever the case of the
    recorded name ("test", "Test", "test split"), and its name is not printed
    a second time (round 110's "held-out test split (test)"). Any other
    partition is named by the plot helpers' partition words
    (_PARTITION_DISPLAY), or as recorded when they have none, never as
    "held-out test split (validation)".
    """
    key = str(partition or "").strip().lower()
    if not key or key in _TEST_PARTITIONS:
        return "held-out test split"
    words = getattr(helpers, "_PARTITION_DISPLAY", None)
    return str((words if isinstance(words, dict) else {}).get(key) or str(partition).strip())


def _base_rate_from_results(results: dict[str, Any]) -> Optional[float]:
    calibration = results.get("calibration")
    if isinstance(calibration, dict) and isinstance(calibration.get("base_rate"), (int, float)):
        return float(calibration["base_rate"])
    predictions = _predictions_payload(results)
    if predictions is not None:
        return float(predictions["y_true"].mean())
    return None


def _fallback_roc_pr(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    curves, derived, single_model, interval = _curves_and_interval(results)
    base_rate = _base_rate_from_results(results)
    if base_rate is None:
        raise _FallbackUnavailable("no base rate is recorded (results.calibration.base_rate)")
    predictions = _predictions_payload(results)
    partition = predictions["partition"] if predictions else "test"
    # Phase 1i round 1: the figure records the SAME partition n the paper's
    # table reports (results/data_report), never the length of a prediction
    # vector that may be a row-dropped view of the split.
    partition_n = _partition_n(results, data_report, partition)
    n_rows = int(partition_n) if partition_n is not None else (
        int(predictions["y_true"].size) if predictions else _analysis_n(results, data_report)
    )
    note = None
    if derived:
        # Batch 49 (49.2): the note says what was done, not who did it, and
        # names the bootstrap only when it is the interval printed (the
        # single-model path takes the metric table's interval when it can).
        note = "Curves were computed from the test-set predictions the analysis recorded"
        if interval == "bootstrap":
            note += (
                "; the AUC interval is a 95% percentile bootstrap over 200 resamples "
                "(seed 42) of the recorded predictions"
            )
        note += "."
    # H17: the model the text calls primary/best must always be in the figure.
    # The helper keeps the primary when it must trim, and draws up to five
    # models (the legend cap); the fallback passes the whole recorded battery.
    best_model = results.get("best_model")
    primary_model = _display_model_name(best_model) if isinstance(best_model, str) and best_model else None
    truncated = False
    model_name = (
        _display_model_name(single_model)
        if single_model
        else "candidate classifiers"
    )
    helpers = _load_plot_helpers()
    metadata = _common_metadata(
        entry, results, data_report, family, model=model_name, sample="held-out test split", partition=partition
    )
    metadata["n"] = n_rows
    extra_bits: list[str] = []
    if note:
        extra_bits.append(note)
    if truncated:
        extra_bits.append("Only the four best-discriminating models are shown.")
    if extra_bits:
        extra_bits.append(
            "Model: "
            + model_name
            + "; sample: "
            + _note_sample_text(partition, helpers)
            + " (n = "
            + format(int(n_rows), ",")
            + ")."
        )
        note = " ".join(extra_bits)
    kwargs: dict[str, Any] = dict(
        curves=curves,
        out_dir=None,
        base_rate=base_rate,
        primary_model=primary_model,
        title=entry.get("title"),
        **metadata,
    )
    if note:
        kwargs["note"] = note
    return helpers.roc_pr_plot, kwargs


# Registered after its definition (the builder table is built at import time
# before this function exists).  A cell that recorded results.roc_curves or
# results.test_predictions gets its ROC/PR figure rebuilt by the host fallback.
FALLBACK_BUILDERS["roc_pr_plot"] = _fallback_roc_pr


def _calibration_bins_from_predictions(predictions: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    y_true = predictions["y_true"]
    y_prob = predictions["y_prob"]
    edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, 11)))
    if edges.size < 3:
        raise _FallbackUnavailable("the recorded predictions have too few distinct values for deciles")
    bins: list[dict[str, Any]] = []
    for index in range(edges.size - 1):
        low, high = edges[index], edges[index + 1]
        if index == edges.size - 2:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(mask.sum())
        if count == 0:
            continue
        observed = float(y_true[mask].mean())
        z = 1.96
        denominator = 1.0 + z * z / count
        centre = (observed + z * z / (2.0 * count)) / denominator
        half = (
            z
            * float(np.sqrt(observed * (1.0 - observed) / count + z * z / (4.0 * count * count)))
            / denominator
        )
        bins.append(
            {
                "predicted": float(y_prob[mask].mean()),
                "observed": observed,
                "n": count,
                "ci_lower": max(0.0, centre - half),
                "ci_upper": min(1.0, centre + half),
            }
        )
    if not bins:
        raise _FallbackUnavailable("no calibration bin could be formed from the predictions")
    return bins


def _fallback_calibration_v2(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    try:
        return _fallback_calibration(entry, results, data_report, labels, family)
    except _FallbackUnavailable:
        pass
    predictions = _predictions_payload(results)
    if predictions is None:
        raise _FallbackUnavailable(
            "results.calibration records no per-bin rows and results.test_predictions is absent"
        )
    bins = _calibration_bins_from_predictions(predictions)
    calibration = results.get("calibration") if isinstance(results.get("calibration"), dict) else {}
    model = calibration.get("model") or predictions["model"]
    if not isinstance(model, str) or not model:
        model = "the fitted model"
    # Batch 49 (49.2, preventive: no recorded sidecar carries the old text):
    # the note says what was done, not who did it.
    note = (
        "Points show the observed outcome proportion within deciles of predicted risk; "
        "vertical lines are Wilson 95% confidence intervals. Bins and intervals were "
        "computed from the test-set predictions the analysis recorded; the lower panel "
        "is the distribution of the recorded predicted probabilities."
    )
    helpers = _load_plot_helpers()
    metadata = _common_metadata(
        entry,
        results,
        data_report,
        family,
        model=_display_model_name(model),
        sample="held-out test split",
        partition=predictions["partition"],
    )
    metadata["n"] = int(predictions["y_true"].size)
    return (
        helpers.calibration_plot,
        dict(
            bins=bins,
            out_dir=None,
            predictions=[float(value) for value in predictions["y_prob"]],
            calibration_intercept=calibration.get("calibration_intercept"),
            calibration_slope=calibration.get("calibration_slope"),
            # These bins are recomputed from the recorded TEST predictions,
            # which are the raw model output: the figure is labelled raw.
            prediction_scale="raw",
            outcome_label=str(data_report.get("outcome_variable") or "the outcome").replace("_", " "),
            title=entry.get("title"),
            note=note,
            **metadata,
        ),
    )


def _fallback_overlap(
    entry: dict[str, Any],
    results: dict[str, Any],
    data_report: dict[str, Any],
    labels: dict[str, str],
    family: str,
) -> tuple[Any, dict[str, Any]]:
    payload = results.get("propensity_scores")
    if not isinstance(payload, dict) or not payload:
        raise _FallbackUnavailable(
            "results.propensity_scores is absent (the analysis did not record the two "
            "propensity-score distributions)"
        )
    treated = payload.get("treated")
    comparison = payload.get("comparison") or payload.get("control") or payload.get("untreated")
    if not isinstance(treated, list) or not isinstance(comparison, list):
        raise _FallbackUnavailable(
            "results.propensity_scores must hold treated and comparison score lists"
        )
    if len(treated) < 10 or len(comparison) < 10:
        raise _FallbackUnavailable("results.propensity_scores distributions are too small to plot")
    trim_bounds: list[float] = []
    positivity = results.get("positivity_diagnostics")
    if isinstance(payload.get("trim_thresholds"), list):
        # Phase 1j WP5: the analysis engine records the bounds of the
        # population its estimators used, beside the scores themselves.
        trim_bounds = [float(value) for value in payload["trim_thresholds"][:2] if isinstance(value, (int, float))]
    elif isinstance(positivity, dict) and isinstance(positivity.get("trim_thresholds"), list):
        trim_bounds = [
            float(value) for value in positivity["trim_thresholds"][:2] if isinstance(value, (int, float))
        ]
    estimates = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
    balance = results.get("balance_diagnostics") if isinstance(results.get("balance_diagnostics"), dict) else {}
    model = "Propensity score model"
    for name in ("M2", "M3"):
        row = estimates.get(name) if isinstance(estimates.get(name), dict) else {}
        if isinstance(row.get("method_name"), str) and row["method_name"].strip():
            model = row["method_name"].split("(", 1)[0].strip()
            break
    if model == "Propensity score model" and isinstance(balance.get("M2"), dict):
        model = "Propensity-score matching"
    helpers = _load_plot_helpers()
    metadata = _common_metadata(
        entry,
        results,
        data_report,
        family,
        model=_display_model_name(model),
        sample="analytic sample",
        partition=str(payload.get("partition") or "full"),
    )
    metadata["n"] = int(len(treated) + len(comparison))
    raw_grp_lbls = payload.get("group_labels")
    is_did_gap = str(results.get("estimand") or "").strip().upper() in ("DID_GAP_CHANGE", "COHORT_GAP_CHANGE") or str(
        results.get("design_type") or ""
    ).lower() in ("did_cross_cohort", "descriptive_cohort_gap")
    if (
        isinstance(raw_grp_lbls, (list, tuple))
        and len(raw_grp_lbls) == 2
        and all(isinstance(g, str) and g.strip() for g in raw_grp_lbls)
    ):
        g1_label, g0_label = str(raw_grp_lbls[0]).strip(), str(raw_grp_lbls[1]).strip()
    elif is_did_gap:
        g1_label, g0_label = "Focal cohort / group", "Reference cohort / group"
    else:
        g1_label, g0_label = "Treated students", "Comparison students"
    overlap_kwargs: dict[str, Any] = dict(
        groups={
            g1_label: [float(value) for value in treated],
            g0_label: [float(value) for value in comparison],
        },
        out_dir=None,
        trim_bounds=trim_bounds,
        title=entry.get("title"),
        **metadata,
    )
    if is_did_gap:
        overlap_kwargs["x_label"] = "Estimated group propensity score"
    return (
        helpers.overlap_plot,
        overlap_kwargs,
    )


FALLBACK_BUILDERS.update(
    {
        "roc_pr_plot": _fallback_roc_pr,
        "calibration_plot": _fallback_calibration_v2,
        "overlap_plot": _fallback_overlap,
    }
)
for _helper in ("roc_pr_plot", "calibration_plot", "overlap_plot"):
    FALLBACK_UNSUPPORTED.pop(_helper, None)
