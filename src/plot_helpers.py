"""
plot_helpers.py — certified APA 7 plotting helpers (Phase 1e, section 3.2-3.3).

Every figure in an EDM-ARS paper is made through one of the helpers in this
module, the same way every analysis goes through analysis_helpers. This file is
copied into the run directory next to analysis_helpers.py before the Analyst's
code executes, so generated code calls "import plot_helpers" — it never imports
from src.*. The module therefore depends only on the standard library, numpy
and matplotlib (sandbox: matplotlib 3.9.3, numpy 1.26.4).

Each helper:

* draws at final size (width 6.5 / 4.5 / 3.25 in, height <= 7 in) so the
  assembler never rescales a figure — rescaling changes the effective font size
  and is exactly how the 1d papers ended up with unreadable figures;
* writes a vector PDF with TrueType fonts embedded (pdf.fonttype=42) and dense
  marks rasterized inside the PDF (rasterized=True) so the file stays small
  without turning the text into pixels;
* writes a recorded sidecar fig_<id>.json recording the model, the estimand,
  the sample/partition, n, the binning, the plotted values, the tick labels and
  the encodings. The release gate refuses a figure whose sidecar is not
  recorded (figure_metadata_missing), so a helper that cannot record the
  contract raises rather than writing a placeholder;
* labels every axis with the quantity and its unit, takes variable and level
  labels from the dataset registry (never the raw code), and names models the
  way a reader says them ("Stacking ensemble", not "StackingEnsemble");
* keeps every label at 8-10 pt at final size and every line >= 0.75 pt;
* uses the Okabe-Ito palette plus distinct markers and line styles so the
  figure still reads in grayscale;
* does not draw a title inside the figure — the APA title is typeset above the
  image from the sidecar.

Helpers
-------
forest_plot             estimates with CIs and a zero line
love_plot               pre/post standardized mean differences, sorted
overlap_plot            mirrored propensity distributions, trim bounds
calibration_plot        deciles of predicted risk, CIs, smoothed curve,
                        prediction histogram underneath
roc_pr_plot             ROC and precision-recall, two panels
attribution_plot        mean |SHAP| bar chart, log-odds units
partial_dependence_plot one small-multiples figure, shared y-axis, rug
psychometric_info_plot  test information / conditional SE curves
loadings_dotplot        standardized loadings with CIs
dif_dotplot             DIF effect sizes with threshold bands
policy_values_plot      policy values with CIs
policy_tree_plot        a learned rule as a tree with readable splits

Calling convention:

    sidecar = plot_helpers.forest_plot(
        rows=[{"label": "Regression adjustment", "estimate": .018,
               "ci_lower": -.001, "ci_upper": .037}],
        out_dir="/path/to/output",
        id="fig_forest_att",
        model="Regression adjustment",
        estimand="average treatment effect",
        sample="analytic sample",
        partition="full",
        n=6142,
        x_label="Average treatment effect on college attendance (probability points)",
    )

The helper returns the sidecar dict; it also writes <id>.pdf and fig_<id>.json
into out_dir.
"""
from __future__ import annotations

import json
import math
import os
import re
import textwrap
import zlib
from typing import Any, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

__all__ = [
    "PlotContractError",
    "OKABE_ITO",
    "PALETTE_ORDER",
    "WIDTH_FULL",
    "WIDTH_MID",
    "WIDTH_NARROW",
    "MAX_HEIGHT",
    "MIN_FONT_PT",
    "MIN_LINE_PT",
    "apply_style",
    "display_model_name",
    "model_encoding",
    "looks_like_raw_code",
    "title_case",
    "forest_plot",
    "love_plot",
    "overlap_plot",
    "calibration_plot",
    "roc_pr_plot",
    "attribution_plot",
    "partial_dependence_plot",
    "psychometric_info_plot",
    "loadings_dotplot",
    "dif_dotplot",
    "policy_values_plot",
    "policy_tree_plot",
    "policy_rule_from_text",
    "caption_encoding_mismatches",
    "infer_encodings_from_sidecar",
    "bounded_number",
]

# ---------------------------------------------------------------------------
# Constants: sizes, palette, encodings
# ---------------------------------------------------------------------------

#: APA 7 allows these figure widths in a 6.5-in text block. Drawn at final size.
WIDTH_FULL = 6.5
WIDTH_MID = 4.5
WIDTH_NARROW = 3.25
ALLOWED_WIDTHS = (WIDTH_FULL, WIDTH_MID, WIDTH_NARROW)

#: A figure plus its number, title and note must fit on one page.
MAX_HEIGHT = 7.0

#: APA 7 body text is a sans-serif face at 8-10 pt at final size.
FONT_BASE = 9.0
FONT_TICK = 8.0
FONT_LEGEND = 8.0
FONT_ANNOT = 8.0
MIN_FONT_PT = 8.0
MAX_FONT_PT = 10.0

#: Hairlines print; anything thinner disappears.
MIN_LINE_PT = 0.75

#: The Okabe-Ito colorblind-safe palette (Okabe & Ito, 2008).
OKABE_ITO: dict[str, str] = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
    "grey": "#999999",
}

#: Order used for series; yellow is reserved for fills because it vanishes on
#: white at 0.75-pt line weights.
PALETTE_ORDER = (
    "blue",
    "orange",
    "bluish_green",
    "vermillion",
    "reddish_purple",
    "sky_blue",
)

#: Distinct line styles and markers carry the encoding in grayscale too.
LINESTYLES = ("-", "--", "-.", ":")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")

#: Canonical model order and per-model encoding, fixed across every figure in a
#: paper (section 3.2: each model keeps the same color and line style in every
#: figure of the paper).
_MODEL_ORDER = (
    "LogisticRegression",
    "ElasticNet",
    "RandomForest",
    "XGBoost",
    "MLP",
    "StackingEnsemble",
    "DecisionTree",
    "GradientBoosting",
    "SVM",
    "KNeighbors",
    "GaussianNB",
)

_MODEL_DISPLAY = {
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
    "GaussianNB": "Gaussian naive Bayes",
}

#: model -> (color name, line style, marker); fixed by position.
_MODEL_ENCODING_TABLE = tuple(
    (
        PALETTE_ORDER[index % len(PALETTE_ORDER)],
        LINESTYLES[index % len(LINESTYLES)],
        MARKERS[index % len(MARKERS)],
    )
    for index in range(len(_MODEL_ORDER))
)
_MODEL_ENCODING = dict(zip(_MODEL_ORDER, _MODEL_ENCODING_TABLE))
_DISPLAY_TO_MODEL_KEY = {display: key for key, display in _MODEL_DISPLAY.items()}

#: Reader-facing names for the certified causal estimator ids (M1-M10), the same
#: names src/tables.py prints.  A figure note never prints an internal method id
#: ("M6"); the 1g smoke ITR Figures 1-2 did, and the reader met "M6
#: doubly-robust policy learning" (section 4.2, H23).
_METHOD_DISPLAY = {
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
_METHOD_PREFIX_RE = re.compile(r"^(M\d+)(?:\s*/\s*M\d+)*\s+")
_MODEL_PHRASE_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Broken casing recorded by generated code: "mc fadden delta R2" is the
    # McFadden ΔR² effect size, and the reader should see it written that way.
    (re.compile(r"\bmc\s*fadden\b", re.IGNORECASE), "McFadden"),
    (re.compile(r"\bdelta[\s_-]*r[\s_-]*\^?\s*2\b", re.IGNORECASE), "ΔR²"),
    (re.compile(r"\bdelta[\s_-]*r\s*2\b", re.IGNORECASE), "ΔR²"),
)
#: Internal sample names are not reader words ("HSLS analytic sample (full)").
_SAMPLE_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    # A dataset prefix on a generic sample label is internal ("HSLS analytic
    # sample"); a dataset prefix on a population label ("HSLS:09 ninth
    # graders") is reader words and is kept.
    (
        re.compile(
            r"^(?:HSLS:?09|HSLS|ELS:?2002|ELS)\s+(?:(?:analytic|analysis)\s+)?sample\b",
            re.IGNORECASE,
        ),
        "sample",
    ),
    (re.compile(r"^sample\b", re.IGNORECASE), "analytic sample"),
    (re.compile(r"\s*\((?:full|analytic(?: sample)?)\)\s*$", re.IGNORECASE), ""),
)
#: Split labels a caller may pass under a different internal name.
#: Levels that name a variable's own overall row, not a distinct level.
_GENERIC_LEVEL_LABELS = frozenset(
    {"overall", "all", "total", "whole sample", "overall sample", "sample"}
)
_SAMPLE_ALIASES = {
    "training sample": "training split",
    "train sample": "training split",
    "evaluation sample": "held-out evaluation split",
    "evaluation sample (test)": "held-out evaluation split",
    "held-out test split": "held-out test split",
    # Phase 1i section 4.3: a split phrase was appended twice when the caller
    # named the split as a "set" ("held-out test set held-out test split", the
    # r2 paired/ho_pred attribution notes).  Normalise the aliases first.
    "held-out test set": "held-out test split",
    "held-out test set (test)": "held-out test split",
    "held out test set": "held-out test split",
    "test set": "held-out test split",
    "test split": "held-out test split",
    "held-out evaluation set": "held-out evaluation split",
    "training set": "training split",
    "train set": "training split",
}
_PARTITION_DISPLAY = {
    "test": "held-out test split",
    "test split": "held-out test split",
    "held-out test split": "held-out test split",
    "held out test split": "held-out test split",
    "train": "training split",
    "train split": "training split",
    "training": "training split",
    "training sample": "training split",
    "evaluation": "held-out evaluation split",
}


def _normalise_model_phrase(text: str) -> str:
    """Strip an internal method id and fix a broken method name (H23)."""
    value = str(text or "").strip()
    prefix = _METHOD_PREFIX_RE.match(value)
    if prefix:
        label = _METHOD_DISPLAY.get(prefix.group(1), "")
        rest = value[prefix.end():].strip()
        if rest and any(
            kw in rest.lower()
            for kw in ("did", "difference-in-differences", "gap-in-gaps", "composition-adjusted", "ml heterogeneity")
        ):
            value = rest[0].upper() + rest[1:]
            for pat, rep in _MODEL_PHRASE_REWRITES:
                value = pat.sub(rep, value)
            return value
        if label and rest:
            # "M6 doubly-robust policy learning" -> "Doubly-robust policy
            # learning", not the label repeated after the id.
            label_tokens = set(re.findall(r"[a-z0-9]+", label.lower()))
            rest_tokens = re.findall(r"[a-z0-9]+", rest.lower())
            # Batch 49 (49.4): a leftover token the analysis wrote in capitals
            # keeps them, so the estimand stays "ATT": "M2 propensity-score
            # matching (ATT)" printed "Propensity-score matching att" in round
            # 110's causal figure notes.
            written = re.findall(r"[A-Za-z0-9]+", rest)
            if [token.lower() for token in written] != rest_tokens:
                written = rest_tokens
            consumed = 0
            for token in rest_tokens:
                if token in label_tokens:
                    consumed += 1
                else:
                    break
            remainder = " ".join(
                original if original.isupper() else token
                for token, original in zip(rest_tokens[consumed:], written[consumed:])
            )
            value = label + ((" " + remainder) if remainder else "")
        elif label:
            value = label
        else:
            value = rest or value
    for pattern, replacement in _MODEL_PHRASE_REWRITES:
        value = pattern.sub(replacement, value)
    return re.sub(r"\s+", " ", value).strip()


def _normalise_sample_name(text: str) -> str:
    """Reader words for a sample name: no dataset prefix, no "(full)"/"(analytic)"."""
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    for pattern, replacement in _SAMPLE_REWRITES:
        value = pattern.sub(replacement, value)
    return value.strip(" ,;.")


def _sample_phrase(sample: str, partition: Optional[str]) -> str:
    """The reader-facing sample phrase, with the partition named only once."""
    sample_text = _normalise_sample_name(sample) or "analytic sample"
    sample_text = _SAMPLE_ALIASES.get(sample_text.lower(), sample_text)
    part = str(partition or "").strip().lower()
    if not part or part in ("full", "analytic", "analytic sample", "full sample"):
        return sample_text
    part_text = _PARTITION_DISPLAY.get(part) or part
    lowered = sample_text.lower()
    if "split" in lowered or lowered == part_text.lower():
        return sample_text
    if lowered in ("analytic sample", "sample", "the sample", "analytic sample (full)"):
        # A generic analytic-sample label beside a split partition would state
        # the wrong sample; the split is what was plotted.
        return part_text
    return sample_text + " " + part_text

#: Wave/item prefixes on a registry label ("X1 Mathematics standardized theta
#: score"): the NCES variable prefix is internal, the rest is reader words.
_VARIABLE_NAME_PREFIX_RE = re.compile(
    r"^(?:X\d|BY[A-Z0-9]*|BS[A-Z0-9]*|F\d[A-Z0-9]*|S\d[A-Z0-9]*|Y\d)\s+"
)
_SCALE_FRAME_RE = re.compile(r"^scale of (?:the )?(?:student'?s'? )?", re.IGNORECASE)


def _reader_label_producer() -> Any:
    """The one reader-label producer (PHASE1I 4.2 I23), when it is importable.

    plot_helpers is vendored into the sandbox as a standalone module, so the
    host import (src.reader_labels) is best effort: the repo path uses the one
    producer; a sandbox copy without it falls back to the same general rule
    implemented here.  Never a second rule when the producer exists.
    """
    try:
        from src import reader_labels  # host / repo import

        return reader_labels
    except Exception:  # noqa: BLE001 - sandbox copy has no src package
        pass
    try:
        import reader_labels  # sandbox copy shipped next to plot_helpers

        return reader_labels
    except Exception:  # noqa: BLE001 - no producer available
        return None


def _reader_variable_label(value: Any) -> str:
    """A reader-visible variable label: no wave prefix, no "Scale of ..." frame.

    Phase 1i section 4.3: the r2 paired attribution figure printed
    "X1 Mathematics standardized theta score" as a tick label.  The shared
    reader-label producer (src/reader_labels.py, owner: names workstream) is the
    ONE producer; this helper calls it when importable and otherwise applies the
    same general rule (wave prefix, "Scale of student's" frame, NCES
    abbreviations) so the vendored sandbox copy stays consistent.
    """
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if not text:
        return text
    producer = _reader_label_producer()
    if producer is not None:
        try:
            return producer.reader_display_text(text)
        except Exception:  # noqa: BLE001 - presentation must not fail the helper
            pass
    text = _VARIABLE_NAME_PREFIX_RE.sub("", text).strip()
    text = _SCALE_FRAME_RE.sub("", text).strip()
    for pattern, replacement in (
        (re.compile(r"\blvl\b", re.IGNORECASE), "level"),
        (re.compile(r"\bprof\b", re.IGNORECASE), "professional"),
    ):
        text = pattern.sub(replacement, text)
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


_RAW_VARIABLE_CODE = re.compile(r"\b[A-Z]{1,3}\d{1,3}[A-Z][A-Z0-9_]*\b")
_SNAKE_CASE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")
_DOTTED_IDENTIFIER = re.compile(
    r"\b(?:results|data_report|measurement_results|estimates)\.[A-Za-z0-9_.]+"
)
_CAMEL_MODEL = re.compile(
    r"\b(?:LogisticRegression|RandomForest|StackingEnsemble|DecisionTree|"
    r"GradientBoosting|ElasticNet|KNeighbors|GaussianNB|RandomForestClassifier|"
    r"GradientBoostingClassifier)\b"
)

_ALLOWED_WIDTH_TOLERANCE = 1e-6

_LATEX_SPECIALS = (
    ("\\\\", r"\textbackslash{}"),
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

_SMALL_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "but",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
        "vs",
        "via",
        "per",
    }
)


class PlotContractError(ValueError):
    """A helper was called with data or metadata it must refuse to plot."""


# ---------------------------------------------------------------------------
# Content checks and display names
# ---------------------------------------------------------------------------


_SANDBOX_SAFE_ACRONYMS: frozenset[str] = frozenset(
    {
        "ACT", "AERA", "AIPW", "ANOVA", "ATC", "ATE", "ATT", "ATU", "AUC",
        "AUPRC", "AUROC", "CATE", "CFA", "CFI", "COVID", "CTT", "DAG", "DID",
        "DIF", "FDR", "GED", "GLM", "GPA", "GRM", "HSLS", "ICC", "IEA", "IPW",
        "IRT", "ISCED", "ITR", "LATE", "NAEP", "NCES", "OECD", "OLS", "PCA",
        "PISA", "PSM", "RMSE", "RMSEA", "ROC", "SAT", "SES", "SHAP", "SMD",
        "SRMR", "STEM", "TIMSS", "TLI", "TMLE", "USA", "VIF", "WLS", "WLSMV",
    }
)
_SANDBOX_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{1,63}")
_SANDBOX_CAMEL_RE = re.compile(r"[a-z][A-Z]")
_SANDBOX_CODE_CACHE: dict[tuple[Any, ...], Optional[re.Pattern[str]]] = {}


def _sandbox_is_code_shaped(name: Any) -> bool:
    if not isinstance(name, str) or not _SANDBOX_ID_RE.fullmatch(name):
        return False
    if name in _SANDBOX_SAFE_ACRONYMS:
        return False
    if "_" in name:
        return True
    if len(name) >= 3 and any(ch.isdigit() for ch in name) and any(ch.isalpha() for ch in name):
        return True
    if len(name) >= 3 and name.isalpha() and name.isupper():
        return True
    return bool(_SANDBOX_CAMEL_RE.search(name))


def _file_sig(path: str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _sandbox_active_code_pattern() -> Optional[re.Pattern[str]]:
    """Fallback when plot_helpers runs flat inside a generated run's sandbox dir."""
    cwd = os.getcwd()
    reg_path = os.path.join(cwd, "registry.yaml")
    if not os.path.isfile(reg_path):
        return None
    manifest_path = os.path.join(cwd, "data_manifest.json")
    report_path = os.path.join(cwd, "data_report.json")
    cache_key = (cwd, _file_sig(manifest_path), _file_sig(report_path))
    if cache_key in _SANDBOX_CODE_CACHE:
        return _SANDBOX_CODE_CACHE[cache_key]
    names: set[str] = set()
    for path, sections in (
        (manifest_path, ("columns", "file_value_labels", "spec_variables")),
        (report_path, ("value_labels", "item_labels")),
    ):
        try:
            with open(path, encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        for section in sections:
            block = payload.get(section)
            if isinstance(block, dict):
                for key in block:
                    if _sandbox_is_code_shaped(key):
                        names.add(key)
            elif isinstance(block, list):
                for item in block:
                    if _sandbox_is_code_shaped(item):
                        names.add(item)
        subset = payload.get("subset")
        if isinstance(subset, dict):
            sub_var = subset.get("variable")
            if _sandbox_is_code_shaped(sub_var):
                names.add(sub_var)
    if not names:
        _SANDBOX_CODE_CACHE[cache_key] = None
        return None
    ordered = sorted(names, key=lambda s: (-len(s), s))
    alt = "|".join(re.escape(n) for n in ordered)
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])((?:" + alt + r")(?:_[A-Za-z0-9_]+)?)(?![A-Za-z0-9_])"
    )
    _SANDBOX_CODE_CACHE[cache_key] = pattern
    return pattern


def _active_declared_code_match(text: str) -> bool:
    """True when *text* carries a code declared by the active generated dataset."""
    try:
        from src import raw_codes as _raw_codes
    except ImportError:
        _raw_codes = None
    if _raw_codes is not None:
        return _raw_codes.search_active_code(text) is not None
    pattern = _sandbox_active_code_pattern()
    return pattern is not None and pattern.search(text) is not None


def looks_like_raw_code(text: Any) -> bool:
    """True when text carries a raw variable code or a code identifier.

    The 1d papers labelled Love-plot rows "X1PAREDU_Ph.D/..." and legends
    "StackingEnsemble"; both are caught here so a helper refuses to draw them.
    Registry labels ("Parental education") pass.
    """
    value = str(text or "")
    return bool(
        _RAW_VARIABLE_CODE.search(value)
        or _SNAKE_CASE.search(value)
        or _DOTTED_IDENTIFIER.search(value)
        or _CAMEL_MODEL.search(value)
        or _active_declared_code_match(value)
    )


def _clean_text(value: Any, field: str, *, required: bool = True) -> str:
    text = "" if value is None else str(value).strip()
    text = re.sub(r"\s+", " ", text)
    if not text:
        if required:
            raise PlotContractError(
                f"{field} is required; a figure without it cannot be recorded"
            )
        return ""
    if looks_like_raw_code(text):
        raise PlotContractError(
            f"{field} looks like a raw variable code or class name ({text!r}); "
            "pass the registry's variable/level label (or display_model_name(...)) instead"
        )
    return text


def display_model_name(name: Any) -> str:
    """StackingEnsemble -> Stacking ensemble; unknown names are spaced out."""
    raw = "" if name is None else str(name).strip()
    if not raw:
        return ""
    if raw in _MODEL_DISPLAY:
        return _MODEL_DISPLAY[raw]
    if re.search(r"[\s()\[\],;:+/]", raw):
        # A phrase ("DIF (McFadden ΔR²)"), not a class name: keep its internal
        # capitals and only make sure the first letter is upper-case.
        head = raw[:1]
        return (head.upper() + raw[1:]) if head.isalpha() and not head.isupper() else raw
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", raw)
    words = [part for part in spaced.split() if part]
    if not words:
        return raw
    first = words[0]
    out = [first[:1].upper() + first[1:] if first[:1].isalpha() and not first.isupper() else first]
    for word in words[1:]:
        # Keep a word that carries its own capitals ("McFadden", "ΔR²"); only
        # a plain lowercase/uppercase word is normalised.  The old rule
        # lower-cased every following word, which is how "McFadden ΔR²" became
        # "mc fadden delta r2" in the 1g smoke INV Figure 2 note (H23).
        out.append(word if (word.isupper() or any(ch.isupper() for ch in word)) else word.lower())
    return " ".join(out)


def _crc_index(name: str, modulus: int) -> int:
    return zlib.crc32(name.encode("utf-8")) % modulus


def model_encoding(name: Any) -> dict[str, str]:
    """The one fixed (color, linestyle, marker) encoding for a model.

    Known model classes take their position in the canonical order; an unknown
    class gets a stable CRC32-based encoding, so two figures that plot the same
    model always draw it the same way.
    """
    raw = "" if name is None else str(name).strip()
    key = raw if raw in _MODEL_ENCODING else _DISPLAY_TO_MODEL_KEY.get(raw, raw)
    if key in _MODEL_ENCODING:
        color_name, linestyle, marker = _MODEL_ENCODING[key]
    else:
        color_name = PALETTE_ORDER[_crc_index(raw, len(PALETTE_ORDER))]
        linestyle = LINESTYLES[_crc_index(raw + "|ls", len(LINESTYLES))]
        marker = MARKERS[_crc_index(raw + "|mk", len(MARKERS))]
    return {
        "color": OKABE_ITO[color_name],
        "color_name": color_name,
        "linestyle": linestyle,
        "marker": marker,
        "display_name": display_model_name(raw),
    }


def _clean_estimand(value: Any) -> str:
    """Estimand vocabulary is a controlled identifier (calibration_curve etc.)."""
    text = "" if value is None else str(value).strip()
    text = re.sub(r"\s+", " ", text)
    if not text:
        raise PlotContractError("estimand is required; a figure without it cannot be recorded")
    if _RAW_VARIABLE_CODE.search(text) or _DOTTED_IDENTIFIER.search(text) or _active_declared_code_match(text):
        raise PlotContractError(f"estimand {text!r} is not a readable estimand name")
    return text


def _clean_model(value: Any) -> tuple[str, str]:
    """Return (display name, source spelling) for a model name.

    A class name such as "StackingEnsemble" is legitimately readable once it is
    written out ("Stacking ensemble"), so it is converted rather than rejected.
    A raw variable code is never legitimate and is rejected.
    """
    source = "" if value is None else str(value).strip()
    source = re.sub(r"\s+", " ", source)
    if not source:
        raise PlotContractError("model is required; a figure without it cannot be recorded")
    if (
        _RAW_VARIABLE_CODE.search(source)
        or _SNAKE_CASE.search(source)
        or _DOTTED_IDENTIFIER.search(source)
        or _active_declared_code_match(source)
    ):
        raise PlotContractError(
            f"model looks like a raw variable code ({source!r}); pass a model name"
        )
    return display_model_name(_normalise_model_phrase(source)), source


def title_case(text: Any) -> str:
    """APA title case, keeping acronyms and model spellings intact."""
    raw = re.sub(r"\s+", " ", str(text or "").strip())
    if not raw:
        return ""
    words = raw.split(" ")
    out: list[str] = []
    for index, word in enumerate(words):
        last = index == len(words) - 1
        out.append(_title_word(word, index, last))
    return " ".join(out)


def _title_word(word: str, index: int, last: bool) -> str:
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
        elif core.lower() in _SMALL_WORDS and index > 0 and not last:
            rebuilt.append(piece)
        else:
            head = piece[:1]
            rebuilt.append(head.upper() + piece[1:] if head.isalpha() else piece)
    return "".join(rebuilt)


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------


def apply_style() -> None:
    """Set the APA figure rcParams these helpers draw with.

    Idempotent and cheap. Called by every helper; exposed so generated code can
    style a one-off panel identically.
    """
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"],
            "font.size": FONT_BASE,
            "axes.labelsize": FONT_BASE,
            "axes.titlesize": FONT_BASE,
            "xtick.labelsize": FONT_TICK,
            "ytick.labelsize": FONT_TICK,
            "legend.fontsize": FONT_LEGEND,
            "axes.linewidth": MIN_LINE_PT,
            "lines.linewidth": 1.0,
            "lines.markersize": 4.0,
            "xtick.major.width": MIN_LINE_PT,
            "ytick.major.width": MIN_LINE_PT,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "axes.edgecolor": "black",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
        }
    )


def _figsize(width: float, height: float) -> tuple[float, float]:
    width = float(width)
    height = float(height)
    if not any(abs(width - allowed) <= _ALLOWED_WIDTH_TOLERANCE for allowed in ALLOWED_WIDTHS):
        raise PlotContractError(
            f"figure width {width!r} in is not one of {ALLOWED_WIDTHS}; "
            "figures are drawn at final size, never rescaled"
        )
    if not (0.8 <= height <= MAX_HEIGHT + _ALLOWED_WIDTH_TOLERANCE):
        raise PlotContractError(f"figure height {height!r} in is outside (0.8, {MAX_HEIGHT}]")
    return width, height


def _check_figure_size(fig: Any) -> None:
    width, height = fig.get_size_inches()
    if not any(abs(width - allowed) <= 1e-3 for allowed in ALLOWED_WIDTHS):
        raise PlotContractError(f"saved figure width {width:.3f} in is not an APA width")
    if height > MAX_HEIGHT + 1e-3:
        raise PlotContractError(f"saved figure height {height:.3f} in exceeds {MAX_HEIGHT} in")


def _style_axis(ax: Any, *, grid: bool = False) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(MIN_LINE_PT)
    ax.tick_params(axis="both", which="major", width=MIN_LINE_PT, length=3.0, labelsize=FONT_TICK)
    ax.tick_params(axis="both", which="minor", width=MIN_LINE_PT, length=1.5)
    ax.xaxis.label.set_size(FONT_BASE)
    ax.yaxis.label.set_size(FONT_BASE)
    if grid:
        ax.grid(True, axis="y", color="#DDDDDD", linewidth=MIN_LINE_PT, zorder=0)
        ax.set_axisbelow(True)


def _legend(ax: Any, *, n_entries: int, **kwargs: Any) -> None:
    """Register a frame-less legend for the figure's reserved bottom band (4.4).

    APA figures do not put a legend on top of the marks. The legend is drawn at
    the bottom of the figure, outside every axes, in space reserved before the
    PDF is saved (see _finalise_legend_layout), so no bar, line, marker or band
    can run under it. More than five entries is refused; label directly or
    split the display.
    """
    if n_entries > 5:
        raise PlotContractError(
            f"a legend with {n_entries} entries is not APA (max 5); label lines "
            "directly or split the display"
        )
    handles = kwargs.pop("handles", None)
    labels = kwargs.pop("labels", None)
    kwargs.pop("loc", None)  # the legend position is owned here, never the caller's
    fig = ax.get_figure()
    specs = getattr(fig, "_dsh_legend_specs", None)
    if specs is None:
        specs = []
        fig._dsh_legend_specs = specs
    specs.append({"ax": ax, "handles": handles, "labels": labels, "n_entries": int(n_entries)})


def _finalise_legend_layout(fig: Any, *, reserved: Optional[dict[str, Any]] = None) -> None:
    """Draw the registered legends in a reserved band below every axes."""
    if getattr(fig, "_dsh_legend_done", False):
        return
    specs = list(getattr(fig, "_dsh_legend_specs", None) or [])
    if not specs:
        return
    handles: list[Any] = []
    labels: list[str] = []
    for spec in specs:
        spec_handles = spec.get("handles")
        spec_labels = spec.get("labels")
        if spec_handles is not None:
            for index, handle in enumerate(spec_handles):
                handles.append(handle)
                labels.append(
                    str(spec_labels[index])
                    if spec_labels is not None and index < len(spec_labels)
                    else str(getattr(handle, "get_label", lambda: "")())
                )
        else:
            axis_handles, axis_labels = spec["ax"].get_legend_handles_labels()
            handles.extend(axis_handles)
            labels.extend(axis_labels)
    if not handles:
        return
    # de-duplicate identical labels (a two-panel figure registers one legend)
    seen: set[str] = set()
    unique_handles: list[Any] = []
    unique_labels: list[str] = []
    for handle, label in zip(handles, labels):
        if label in seen:
            continue
        seen.add(label)
        unique_handles.append(handle)
        unique_labels.append(label)
    total = len(unique_handles)
    if total < 2:
        # Section 4.2 (H23): no one-entry legends.  A single series is named by
        # the title and the note, not by a legend that repeats one label (the
        # 1g smoke CAL Figure 2 shipped a one-entry "Test information" legend).
        fig._dsh_legend_done = True
        return
    ncol = min(3, max(1, total))
    rows = max(1, int(math.ceil(total / float(ncol))))
    band = 0.0 if reserved and not reserved.get("band") else min(0.32, 0.06 + 0.055 * rows)
    fig._dsh_legend_done = True
    legend = fig.legend(
        unique_handles,
        unique_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.006),
        ncol=ncol,
        frameon=False,
        fontsize=FONT_LEGEND,
        handlelength=2.2,
    )
    if not band:
        return
    engine = getattr(fig, "get_layout_engine", lambda: None)()
    if engine is not None:
        # A constrained-layout figure owns its own layout; calling
        # tight_layout() would switch the engine, warn, and undo it.
        try:
            fig.canvas.draw()
        except Exception:  # noqa: BLE001 - a layout failure must not lose the figure
            pass
    else:
        try:
            fig.tight_layout(rect=(0.0, band, 1.0, 1.0))
        except Exception:  # noqa: BLE001 - a layout failure must not lose the figure
            pass
    # The legend must sit BELOW every axes decoration (tick labels, axis
    # labels).  A tight_layout rect alone is not enough: a figure whose
    # GridSpec carries hspace is incompatible with tight_layout (it warns and
    # does nothing), and the 1g smoke DRP Figure 2 legend printed on top of the
    # x-axis label.  Measure the drawn boxes and shift the axes up until the
    # reserved band is clear.
    try:
        renderer = _ensure_renderer(fig)
        if renderer is None:
            return
        fig.canvas.draw()
        fig_height = float(fig.bbox.height) or 1.0
        legend_box = legend.get_window_extent(renderer)
        legend_top = float(legend_box.y1) / fig_height
        for _attempt in range(3):
            decoration_bottom: Optional[float] = None
            for axis in getattr(fig, "axes", []):
                if axis.get_visible() is False:
                    continue
                for artist in (axis.xaxis.label, *list(axis.get_xticklabels())):
                    try:
                        box = artist.get_window_extent(renderer)
                    except Exception:  # noqa: BLE001
                        continue
                    if float(box.height) <= 0:
                        continue
                    bottom = float(box.y0) / fig_height
                    decoration_bottom = bottom if decoration_bottom is None else min(decoration_bottom, bottom)
            if decoration_bottom is None:
                break
            gap = 0.008
            if decoration_bottom >= legend_top + gap:
                break
            shift = legend_top + gap - decoration_bottom
            new_bottom = min(0.60, float(fig.subplotpars.bottom) + shift)
            fig.subplots_adjust(bottom=new_bottom)
            fig.canvas.draw()
    except Exception:  # noqa: BLE001 - a layout failure must not lose the figure
        pass

def _apply_limits(
    ax: Any,
    *,
    xlim: Optional[Sequence[float]] = None,
    ylim: Optional[Sequence[float]] = None,
) -> None:
    if xlim is not None:
        low, high = float(xlim[0]), float(xlim[1])
        if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
            raise PlotContractError(f"xlim must be two increasing finite numbers, got {xlim!r}")
        ax.set_xlim(low, high)
    if ylim is not None:
        low, high = float(ylim[0]), float(ylim[1])
        if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
            raise PlotContractError(f"ylim must be two increasing finite numbers, got {ylim!r}")
        ax.set_ylim(low, high)


# ---------------------------------------------------------------------------
# Sidecar and caption machinery
# ---------------------------------------------------------------------------


def _normalise_id(value: Any) -> str:
    raw = "" if value is None else str(value).strip()
    if not raw:
        raise PlotContractError("a figure id is required")
    raw = re.sub(r"\.pdf$", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"^fig_", "", raw)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", raw):
        raise PlotContractError(f"figure id {value!r} must be alphanumeric with _ or - only")
    return raw


def _figure_path(out_dir: str, figure_id: str) -> str:
    return os.path.join(str(out_dir), figure_id + ".pdf")


def _sidecar_path(out_dir: str, figure_id: str) -> str:
    return os.path.join(str(out_dir), "fig_" + figure_id + ".json")


def _latex_escape(text: Any) -> str:
    value = str(text if text is not None else "")
    for source, target in _LATEX_SPECIALS:
        value = value.replace(source, target)
    return value


def _as_float(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise PlotContractError(f"{field} must be a number, got {value!r}") from None
    if not math.isfinite(number):
        raise PlotContractError(f"{field} must be finite, got {value!r}")
    return number


def _opt_float(value: Any, field: str) -> Optional[float]:
    if value is None:
        return None
    return _as_float(value, field)


def _as_count(value: Any, field: str) -> int:
    number = _as_float(value, field)
    if number <= 0 or abs(number - round(number)) > 1e-9:
        raise PlotContractError(f"{field} must be a positive integer, got {value!r}")
    return int(round(number))


def _as_nonnegative_count(value: Any, field: str) -> int:
    """A bin count may be zero: an empty bin is a fact the calibration check sees."""
    number = _as_float(value, field)
    if number < 0 or abs(number - round(number)) > 1e-9:
        raise PlotContractError(f"{field} must be a non-negative integer, got {value!r}")
    return int(round(number))


def _clean_labels(values: Sequence[Any], field: str) -> list[str]:
    return [_clean_text(value, field) for value in values]


def _default_title(kind: str, *, model: str, sample: str) -> str:
    model_phrase = f" for {display_model_name(model)}" if model else ""
    titles = {
        "forest": f"Forest Plot of Estimates{model_phrase}",
        "love": "Standardized Mean Differences Before and After Adjustment",
        "overlap": "Distribution of Estimated Propensity Scores by Group",
        "calibration": f"Calibration of Predicted Probabilities{model_phrase}",
        "roc_pr": f"Discrimination and Precision Recall Curves{model_phrase}",
        "attribution": f"Feature Attribution{model_phrase}",
        "partial_dependence": f"Partial Dependence of Predicted Probabilities{model_phrase}",
        "psychometric_info": "Test Information and Conditional Standard Error",
        "loadings": "Standardized Factor Loadings With Confidence Intervals",
        "dif": "Differential Item Functioning Effect Sizes",
        "policy_values": "Estimated Policy Values With Confidence Intervals",
        "policy_tree": "Learned Treatment Rule",
    }
    return titles.get(kind, f"{kind.replace('_', ' ').title()} Display")


def _default_note(kind: str, *, model: str, sample: str, n: int, partition: Optional[str]) -> str:
    sample_phrase = sample
    if partition:
        sample_phrase += f" ({partition})"
    model_phrase = display_model_name(model) if model else "the fitted model"
    notes = {
        "forest": (
            "Points are point estimates and horizontal lines are 95% confidence "
            "intervals; the dashed vertical line marks no difference. "
            f"Estimates are from {model_phrase} on the {sample_phrase} (n = {n:,})."
        ),
        "love": (
            "Circles show absolute standardized mean differences before adjustment "
            "and squares show them after adjustment; the dashed vertical line marks "
            f"the 0.1 balance threshold. Sample: {sample_phrase} (n = {n:,})."
        ),
        "overlap": (
            "Bars show the distribution of estimated propensity scores for each "
            "group; the dashed vertical lines mark the trimming bounds. "
            f"Sample: {sample_phrase} (n = {n:,})."
        ),
        "calibration": (
            "Points show the observed outcome proportion within deciles of predicted "
            "risk and vertical lines are 95% confidence intervals; the diagonal is "
            "perfect calibration and the smoothed line summarises the bins. The lower "
            f"panel shows the distribution of predicted probabilities. Model: "
            f"{model_phrase}; sample: {sample_phrase} (n = {n:,})."
        ),
        "roc_pr": (
            "The left panel shows receiver operating characteristic curves and the "
            "right panel shows precision-recall curves. The diagonal line is chance "
            f"and the horizontal line is the outcome base rate. Models: {model_phrase}; "
            f"sample: {sample_phrase} (n = {n:,})."
        ),
        "attribution": (
            "Bars show mean absolute SHAP values in log-odds units; larger values mean "
            f"the feature moves the predicted log-odds more. Model: {model_phrase}; "
            f"sample: {sample_phrase} (n = {n:,})."
        ),
        "partial_dependence": (
            "Each panel shows the partial dependence of the predicted probability on "
            "one feature; tick marks along the baseline show the distribution of "
            f"observed values. Model: {model_phrase}; sample: {sample_phrase} "
            f"(n = {n:,})."
        ),
        "psychometric_info": (
            "Curves show the test information (or conditional standard error) across "
            f"the latent trait. Model: {model_phrase}; sample: {sample_phrase} "
            f"(n = {n:,})."
        ),
        "loadings": (
            "Points are standardized loadings and horizontal lines are 95% confidence "
            f"intervals. Model: {model_phrase}; sample: {sample_phrase} (n = {n:,})."
        ),
        "dif": (
            "Points are DIF effect sizes and horizontal lines are 95% confidence "
            "intervals; shaded bands mark the negligible and moderate flagging "
            f"thresholds. Model: {model_phrase}; sample: {sample_phrase} (n = {n:,})."
        ),
        "policy_values": (
            "Points are estimated policy values and horizontal lines are 95% "
            f"confidence intervals. Model: {model_phrase}; sample: {sample_phrase} "
            f"(n = {n:,})."
        ),
        "policy_tree": (
            "Each internal node gives a split on a named covariate; leaves report the "
            f"recommended action and its estimated value. Model: {model_phrase}; "
            f"sample: {sample_phrase} (n = {n:,})."
        ),
    }
    return notes.get(kind, f"Model: {model_phrase}; sample: {sample_phrase} (n = {n:,}).")


# ---------------------------------------------------------------------------
# Phase 1f section 4.3: recorded encodings -> titles and notes
# ---------------------------------------------------------------------------
#: The canonical encodings a helper records in its sidecar. Titles and notes
#: are generated from THIS record only: a note may mention confidence intervals
#: only when interval marks were drawn, "before and after" only when two
#: panels/series record the two states, a dashed bound line only when the
#: recorded line is dashed and inside the axis domain. The release check
#: figure_caption_encoding_mismatch compares the final caption with this record.
ENCODINGS_SCHEMA = "phase1f-encodings-v1"

_REFERENCE_ROLES = {
    "chance_line": "chance",
    "chance": "chance",
    "base_rate_line": "base rate",
    "base_rate": "base rate",
    "threshold_line": "balance threshold",
    "threshold": "balance threshold",
    "reference_line": "reference",
    "reference": "reference",
    "trim_bounds_style": "trimming bounds",
    "trim_bounds": "trimming bounds",
    "bounds": "trimming bounds",
    "zero_line": "no difference",
    "no_difference": "no difference",
    "diagonal": "perfect calibration",
    "perfect_calibration": "perfect calibration",
}

#: Phase 1g section 4.5: each reference-line role is a complete noun phrase in
#: this registry, so a generated sentence reads "The dashed line marks no
#: difference" / "The dotted line marks chance level", never "marks the no
#: difference".  A hint or flat encoding may name a role; the phrase a reader
#: sees is always this registry's.
REFERENCE_ROLE_PHRASES: dict[str, str] = {
    "chance": "chance level",
    "chance level": "chance level",
    "base rate": "the base rate",
    "balance threshold": "the balance threshold",
    "trimming bounds": "the trimming bounds",
    "no difference": "no difference",
    "zero": "no difference",
    "perfect calibration": "perfect calibration",
    "reference": "a reference level",
    "reference level": "a reference level",
    "flagging threshold": "the flagging thresholds",
    "flagging thresholds": "the flagging thresholds",
}

#: Phase 1g section 4.4: the one registry key the drawn DIF threshold and the
#: stated rule both come from. The certified psychometrics rule (skills/
#: methodology/psychometrics-measurement-protocol/SKILL.md, analysis_helpers
#: psy_dif docstring): flagged iff p_overall < .01 AND McFadden delta-R2 >= .02,
#: with .05 a large effect. The helper draws these values; the release check
#: (figure_checks threshold_mismatch) compares the drawn values against the
#: rule the spec states, falling back to this registry.
DIF_DECISION_RULE: dict[str, Any] = {
    "label": "McFadden ΔR²",
    "flag": 0.02,
    "large": 0.05,
    "p_threshold": 0.01,
    "rule_text": (
        "A DIF effect is flagged if and only if p < .01 and the McFadden "
        "ΔR² is at least .02; .05 is a large effect."
    ),
    "thresholds": [0.02, 0.05],
    "bands": [
        {"lower": 0.0, "upper": 0.02, "label": "Negligible"},
        {"lower": 0.02, "upper": 0.05, "label": "Moderate"},
    ],
}

_INTERVAL_WORDS = ("confidence interval", "credible interval", "error bar", "interval mark", "95% ci", " ci ")
_BAND_WORDS = ("band", "shaded")
_STYLE_WORDS = ("dashed", "dotted", "solid", "dash-dot", "dashdot")
_NOT_DRAWN_WORDS = ("not drawn", "no interval", "absent", "none", "not recorded")


def _flatten_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return " ".join(str(key) + " " + _flatten_text(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return " ".join(_flatten_text(item) for item in value)
    return "" if value is None else str(value)


def _style_word(text: Any) -> Optional[str]:
    lowered = str(text or "").lower()
    for style in _STYLE_WORDS:
        if style in lowered:
            return "dash-dot" if style == "dashdot" else style
    return None


def _role_from_key(key: str) -> str:
    lowered = key.lower()
    if lowered in _REFERENCE_ROLES:
        return _REFERENCE_ROLES[lowered]
    for token, role in _REFERENCE_ROLES.items():
        if token in lowered:
            return role
    if "bound" in lowered:
        return "trimming bounds"
    return "reference"


def _reference_lines_from_flat(flat: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Reference lines the helper recorded as drawn (role + line style)."""
    lines: list[dict[str, Any]] = []
    for key, value in flat.items():
        key_l = str(key).lower()
        is_line_key = (
            "line" in key_l
            or "reference" in key_l
            or "chance" in key_l
            or "threshold" in key_l
            or "bound" in key_l
            or "diagonal" in key_l
        )
        if not is_line_key:
            continue
        role = _role_from_key(key_l)
        style: Optional[str] = None
        line_value: Optional[float] = None
        if isinstance(value, Mapping):
            style = _style_word(value.get("style") or value.get("linestyle") or value.get("line_style"))
            label = str(value.get("label") or value.get("role") or "").strip()
            if label:
                role = label.lower()
            raw_value = value.get("value")
            try:
                line_value = float(raw_value) if raw_value is not None else None
            except (TypeError, ValueError):
                line_value = None
        elif isinstance(value, str):
            lowered = value.lower()
            if any(word in lowered for word in _NOT_DRAWN_WORDS):
                continue
            style = _style_word(value)
            # The role can live in the value text ("diagonal dotted line
            # (perfect calibration)"), not only in the encoding key.
            if "calibration" in lowered and "diagonal" in lowered:
                role = "perfect calibration"
            elif "chance" in lowered:
                role = "chance"
            elif "base rate" in lowered:
                role = "base rate"
            elif "no difference" in lowered or "zero" in lowered:
                role = "no difference"
            elif "bound" in lowered or "trim" in lowered:
                role = "trimming bounds"
        lines.append({"role": role, "style": style, "value": line_value, "source": str(key)})
    return lines


def _bands_from_flat(flat: Mapping[str, Any]) -> list[dict[str, Any]]:
    bands: list[dict[str, Any]] = []
    raw = flat.get("bands")
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, Mapping):
                try:
                    lower = float(item.get("lower"))
                    upper = float(item.get("upper"))
                except (TypeError, ValueError):
                    continue
                bands.append(
                    {
                        "label": str(item.get("label") or "threshold"),
                        "lower": lower,
                        "upper": upper,
                    }
                )
    return bands


def _interval_marks_from_flat(
    flat: Mapping[str, Any], values: Any
) -> dict[str, Any]:
    text = _flatten_text(flat).lower()
    drawn = any(word in text for word in _INTERVAL_WORDS)
    rows: list[Mapping[str, Any]] = []
    if isinstance(values, list):
        rows = [row for row in values if isinstance(row, Mapping)]
    elif isinstance(values, Mapping):
        for key in ("items", "rows", "bins"):
            candidate = values.get(key)
            if isinstance(candidate, list):
                rows = [row for row in candidate if isinstance(row, Mapping)]
                break
    if not drawn:
        drawn = any(
            row.get("ci_lower") is not None and row.get("ci_upper") is not None
            for row in rows
        )
    if not drawn:
        return {"drawn": False, "level": None, "orientation": None, "width_pt": None}
    level: Optional[int] = None
    match = re.search(r"(\d{2})\s*%\s*confidence", text)
    if match:
        level = int(match.group(1))
    orientation: Optional[str] = None
    if "horizontal" in text:
        orientation = "horizontal"
    elif "vertical" in text:
        orientation = "vertical"
    return {
        "drawn": True,
        "level": level,
        "orientation": orientation,
        "width_pt": float(MIN_LINE_PT),
    }


def _series_from_flat(
    flat: Mapping[str, Any], tick_labels: Sequence[Any]
) -> list[dict[str, Any]]:
    series: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(name: Any, source: str) -> None:
        label = str(name or "").strip()
        if label and label.lower() not in seen:
            seen.add(label.lower())
            series.append({"name": label, "source": source})

    for key in ("models", "curves", "series", "groups", "group_color", "orientation"):
        value = flat.get(key)
        if isinstance(value, Mapping):
            for name in value:
                add(name, key)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, Mapping):
                    add(item.get("name") or item.get("label"), key)
                elif isinstance(item, str):
                    add(item, key)
    for label in tick_labels or ():
        add(label, "tick_labels")
    return series


def _distinct_panels(axes: Sequence[Any]) -> list[Any]:
    """The axes that are separate panels (Phase 1j WP5).

    A twin axis (matplotlib twinx) shares its host's box: it is a second y-scale
    on the same panel, not a panel of its own. Axes with an identical box are
    one panel; the first one drawn stands for it.
    """
    seen: set[tuple[float, ...]] = set()
    panels: list[Any] = []
    for axis in axes:
        try:
            box = axis.get_position()
            key = (round(float(box.x0), 6), round(float(box.y0), 6), round(float(box.x1), 6), round(float(box.y1), 6))
        except Exception:  # noqa: BLE001 - no geometry: keep the axis as its own panel
            panels.append(axis)
            continue
        if key in seen:
            continue
        seen.add(key)
        panels.append(axis)
    return panels


def _panel_layout(axes: Sequence[Any]) -> tuple[str, list[Optional[list[float]]]]:
    """The drawn panel geometry: "stacked", "side_by_side", "grid" or "single".

    Section 4.2 (H23): panel words in the caption ("left", "upper") are read
    from where the axes actually sit, never assumed.  The 1g smoke INV Figure 2
    was drawn as two stacked facets while its note said "left panel ... right
    panel".
    """
    boxes: list[Optional[list[float]]] = []
    axes = _distinct_panels(axes)
    for axis in axes:
        try:
            box = axis.get_position()
            boxes.append([float(box.x0), float(box.y0), float(box.x1), float(box.y1)])
        except Exception:  # noqa: BLE001 - a broken axis is no geometry evidence
            boxes.append(None)
    if len(axes) <= 1:
        return "single", boxes
    if any(box is None for box in boxes):
        return "unknown", boxes
    x_starts = [box[0] for box in boxes if box]
    y_starts = [box[1] for box in boxes if box]
    if max(x_starts) - min(x_starts) < 1e-6 and len({round(value, 6) for value in y_starts}) == len(y_starts):
        return "stacked", boxes
    if max(y_starts) - min(y_starts) < 1e-6 and len({round(value, 6) for value in x_starts}) == len(x_starts):
        return "side_by_side", boxes
    return "grid", boxes


def _panel_position_words(layout: str) -> tuple[str, str]:
    """The two words a two-panel caption uses, from the recorded layout."""
    if layout == "stacked":
        return "upper", "lower"
    return "left", "right"


def _panel_rows(
    fig: Any, kind: str
) -> list[dict[str, Any]]:
    """The panels actually drawn, with their titles (never inferred from prose)."""
    axes = _distinct_panels([axis for axis in getattr(fig, "axes", []) if axis.get_visible()])
    _, panel_boxes = _panel_layout(axes)
    panels: list[dict[str, Any]] = []
    for index, axis in enumerate(axes):
        # get_title() returns the CENTRED title only; a left-aligned facet
        # title (DIF's group label) is a different artist.
        title = ""
        for location in ("center", "left", "right"):
            try:
                candidate = str(axis.get_title(loc=location) or "").strip()
            except TypeError:  # pragma: no cover - very old matplotlib
                candidate = str(axis.get_title() or "").strip() if location == "center" else ""
            if candidate:
                title = candidate
                break
        if not title:
            x_label = str(axis.get_xlabel() or "").strip()
            y_label = str(axis.get_ylabel() or "").strip()
            title = x_label or y_label or ("Panel " + chr(65 + index) if len(axes) > 1 else "")
        panel: dict[str, Any] = {"index": index + 1, "title": title}
        box = panel_boxes[index] if index < len(panel_boxes) else None
        if box:
            panel["bbox"] = box
        panels.append(panel)
    layout, _boxes = _panel_layout(axes)
    if layout == "stacked" and len(panels) >= 2:
        by_top = sorted(
            range(len(panels)),
            key=lambda index: -((panels[index].get("bbox") or [0, 0, 0, 0])[1]),
        )
        for rank, index in enumerate(by_top):
            panels[index]["position"] = "upper" if rank == 0 else "lower"
    elif layout == "side_by_side" and len(panels) >= 2:
        by_left = sorted(
            range(len(panels)),
            key=lambda index: (panels[index].get("bbox") or [0, 0, 0, 0])[0],
        )
        for rank, index in enumerate(by_left):
            panels[index]["position"] = "left" if rank == 0 else "right"
    if not panels:
        panels = [{"index": 1, "title": ""}]
    if len(panels) > 1:
        descriptions = {
            ("roc_pr", 0): "receiver operating characteristic curves",
            ("roc_pr", 1): "precision-recall curves",
            ("calibration", 0): "calibration of the predicted probabilities",
            ("calibration", 1): "the distribution of predicted probabilities",
        }
        for index, panel in enumerate(panels):
            description = descriptions.get((kind, index))
            if description:
                panel["description"] = description
        if not panels[0].get("description") and panels[0]["title"]:
            panels[0]["description"] = panels[0]["title"][:1].lower() + panels[0]["title"][1:]
        if len(panels) == 2 and not panels[1].get("description") and panels[1]["title"]:
            panels[1]["description"] = panels[1]["title"][:1].lower() + panels[1]["title"][1:]
    elif panels[0]["title"]:
        panels[0]["description"] = panels[0]["title"][:1].lower() + panels[0]["title"][1:]
    return panels


def _axis_domains(fig: Any) -> dict[str, list[float]]:
    domains: dict[str, list[float]] = {}
    axes = [axis for axis in getattr(fig, "axes", []) if axis.get_visible()]
    for index, axis in enumerate(axes):
        suffix = "" if len(axes) == 1 else "_p" + str(index + 1)
        try:
            domains["x" + suffix] = [float(value) for value in axis.get_xlim()]
            domains["y" + suffix] = [float(value) for value in axis.get_ylim()]
        except Exception:  # noqa: BLE001 - a broken axis must still record the rest
            continue
    if len(axes) > 1 and "x_p1" in domains and "x_p2" in domains:
        # A bound drawn on both panels is "inside the axis" when it is inside
        # every recorded x domain; record the union as the overall x domain.
        domains["x"] = [min(domain[0] for domain in domains.values() if domain is not domains.get("y")),
                        max(domain[1] for key, domain in domains.items() if key.startswith("x"))]
        domains["y"] = [min(domain[0] for key, domain in domains.items() if key.startswith("y")),
                        max(domain[1] for key, domain in domains.items() if key.startswith("y"))]
    return domains


def _mark_types(fig: Any) -> list[str]:
    marks: list[str] = []
    for axis in getattr(fig, "axes", []):
        if axis.get_visible() is False:
            continue
        if axis.patches:
            marks.append("bars")
        if any(line.get_linestyle() not in ("None", " ") for line in axis.lines):
            marks.append("lines")
        if any(line.get_marker() not in (None, "None", " ") for line in axis.lines):
            marks.append("points")
        if axis.containers:
            marks.append("interval marks")
        if axis.collections:
            marks.append("points or spans")
    return sorted(set(marks))


def _is_data_artist(artist: Any, axis: Any) -> bool:
    """True for an artist drawn in data coordinates (not a reference/bound line).

    A full-span axvline/axhline uses a blended transform and is a reference
    line, not a plotted observation; only transData artists are audited for
    clipping.
    """
    try:
        transform = artist.get_transform()
    except Exception:  # noqa: BLE001
        return False
    try:
        return transform == axis.transData
    except Exception:  # noqa: BLE001
        return False


def _data_fit_audit(fig: Any) -> dict[str, Any]:
    """Section 4.2 (H23): every plotted point and interval lies inside the axes.

    The 1g smoke DRP Figure 2 limited its y-axis to the predicted range, so the
    four lowest-risk bins and their intervals were off the plot; nothing said
    so.  The helper now records the measured fit so the release check can see
    it and report figure_data_clipped.
    """
    clipped: list[dict[str, Any]] = []
    axes_report: dict[str, dict[str, list[float]]] = {}
    axes = [axis for axis in getattr(fig, "axes", []) if axis.get_visible()]
    for index, axis in enumerate(axes):
        panel = "p" + str(index + 1)
        try:
            x_limits = [float(value) for value in axis.get_xlim()]
            y_limits = [float(value) for value in axis.get_ylim()]
        except Exception:  # noqa: BLE001
            continue
        axes_report[panel] = {"x": x_limits, "y": y_limits}
        lines: list[Any] = [line for line in axis.lines if _is_data_artist(line, axis)]
        for container in getattr(axis, "containers", []) or []:
            for line in getattr(container, "lines", []) or []:
                sub_lines = line if isinstance(line, (list, tuple)) else [line]
                for sub in sub_lines:
                    if hasattr(sub, "get_xydata"):
                        lines.append(sub)
        for line in lines:
            try:
                points = line.get_xydata()
            except Exception:  # noqa: BLE001
                points = None
            if points is None or (len(points) and not hasattr(points[0], "__len__")):
                # A LineCollection (the error-bar stems and caps) records
                # segments instead of a single xy array.
                segments = []
                try:
                    segments = list(line.get_segments())
                except Exception:  # noqa: BLE001
                    segments = []
                points = [point for segment in segments for point in segment]
            for x_value, y_value in points:
                try:
                    x_float, y_float = float(x_value), float(y_value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x_float) and not (
                    x_limits[0] - 1e-9 <= x_float <= x_limits[1] + 1e-9
                ):
                    clipped.append({"panel": panel, "axis": "x", "kind": "point", "value": x_float})
                if math.isfinite(y_float) and not (
                    y_limits[0] - 1e-9 <= y_float <= y_limits[1] + 1e-9
                ):
                    clipped.append({"panel": panel, "axis": "y", "kind": "point", "value": y_float})
        for patch in getattr(axis, "patches", []) or []:
            if not _is_data_artist(patch, axis):
                continue
            try:
                bounds = patch.get_bbox()
            except Exception:  # noqa: BLE001
                continue
            for axis_name, low, high, limits in (
                ("x", float(bounds.x0), float(bounds.x1), x_limits),
                ("y", float(bounds.y0), float(bounds.y1), y_limits),
            ):
                for value in (low, high):
                    if not (limits[0] - 1e-9 <= value <= limits[1] + 1e-9):
                        clipped.append(
                            {"panel": panel, "axis": axis_name, "kind": "bar", "value": value}
                        )
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, float]] = set()
    for item in clipped:
        key = (str(item["panel"]), str(item["axis"]), round(float(item["value"]), 9))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return {
        "limits_hold": not deduped,
        "clipped": deduped[:20],
        "n_clipped": len(deduped),
        "axes": axes_report,
    }


def _reference_line_visible(
    line: Mapping[str, Any], encodings: Mapping[str, Any]
) -> bool:
    """A bound line the note may mention must be inside the recorded x domain."""
    value = line.get("value")
    if value is None:
        return True
    domains = encodings.get("axis_domains") or {}
    domain = domains.get("x") or domains.get("x_p1")
    if not domain or len(domain) != 2:
        return True
    return float(domain[0]) - 1e-9 <= float(value) <= float(domain[1]) + 1e-9


#: Phase 1g section 4.1: encodings come from the artists that were actually
#: drawn -- interval marks with non-zero length, reference lines, bands, legend
#: handles, node positions and axis domains.  A helper's hint may add a
#: DESCRIPTION (a role, a confidence level, a panel's wording) but never a
#: fact: when the hint asserts an element the artists do not show, the record
#: keeps the artists' fact and stores the disagreement in encodings["conflicts"].
#: The release check turns a recorded conflict into a finding, so a template or
#: a helper can no longer claim a line/band/interval that is not in the drawing
#: (H16-H18's root cause).


def _ensure_renderer(fig: Any) -> Any:
    """A renderer for measurement, whatever backend the caller left active.

    The 1f figures were drawn in a sandbox where fig.canvas was not always
    renderer-capable; _collision_audit recorded checked: false and the figure
    shipped unaudited (I9).  Attaching an Agg canvas makes the audit run on
    every figure, and it makes band geometry measurable.
    """
    try:
        return fig.canvas.get_renderer()
    except Exception:  # noqa: BLE001 - attach a renderer-capable canvas
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            fig.set_canvas(FigureCanvasAgg(fig))
            return fig.canvas.get_renderer()
        except Exception:  # noqa: BLE001 - measurement impossible: record it
            return None


def _visible_axes(fig: Any) -> list[Any]:
    return [axis for axis in getattr(fig, "axes", []) if axis.get_visible() is not False]


def _linestyle_style(value: Any) -> Optional[str]:
    return {
        "-": "solid",
        "--": "dashed",
        ":": "dotted",
        "-.": "dash-dot",
        "solid": "solid",
        "dashed": "dashed",
        "dotted": "dotted",
        "dashdot": "dash-dot",
        "dash-dot": "dash-dot",
    }.get(str(value or "").strip().lower())


def _data_equal(first: Any, second: Any) -> bool:
    try:
        left = float(first)
        right = float(second)
    except (TypeError, ValueError):
        return first is None and second is None
    return abs(left - right) <= 1e-9


def _artist_reference_lines(fig: Any, kind: str) -> list[dict[str, Any]]:
    """The reference lines that are actually stroked on the axes."""
    lines: list[dict[str, Any]] = []
    for panel_index, axis in enumerate(_visible_axes(fig), start=1):
        for line in axis.lines:
            try:
                data = line.get_xydata()
            except Exception:  # noqa: BLE001
                continue
            if data is None or len(data) != 2:
                continue
            try:
                in_data = line.get_transform() is axis.transData
            except Exception:  # noqa: BLE001
                in_data = True
            style = _linestyle_style(line.get_linestyle()) or "solid"
            try:
                x0, y0 = float(data[0][0]), float(data[0][1])
                x1, y1 = float(data[1][0]), float(data[1][1])
            except (TypeError, ValueError):
                continue
            if not in_data:
                # axvline/axhline draw in a blended coordinate system; the data
                # coordinate is the axis-parallel one.
                if abs(x0 - x1) <= 1e-12:
                    lines.append(
                        {
                            "role": "",
                            "style": style,
                            "orientation": "vertical",
                            "value": x0,
                            "panel": panel_index,
                            "source": "artist",
                        }
                    )
                elif abs(y0 - y1) <= 1e-12:
                    lines.append(
                        {
                            "role": "",
                            "style": style,
                            "orientation": "horizontal",
                            "value": y0,
                            "panel": panel_index,
                            "source": "artist",
                        }
                    )
                continue
            if (
                abs(x0 - y0) <= 1e-9
                and abs(x1 - y1) <= 1e-9
                and abs(x0 - x1) > 1e-12
            ):
                lines.append(
                    {
                        "role": "chance" if kind == "roc_pr" else "perfect calibration",
                        "style": style,
                        "orientation": "diagonal",
                        "value": None,
                        "panel": panel_index,
                        "source": "artist",
                    }
                )
    return lines


def _wrap_axis_label(text: str, max_chars: int = 34) -> str:
    """Wrap a long axis label so it fits inside the figure canvas (section 4.3).

    The r2 psy_hsls DIF figure's x-axis label ran past the figure's right edge
    and was clipped mid-glyph; matplotlib does not wrap it, so the producer
    does.  Prefer a break before a parenthetical unit.
    """
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(value) <= max_chars:
        return value
    match = re.match(r"^(.{4,}?) (\(.*\))$", value)
    if match and len(match.group(2)) <= max_chars:
        return match.group(1) + "\n" + match.group(2)
    import textwrap

    return "\n".join(textwrap.wrap(value, width=max_chars))


def _display_length(axis: Any, first: tuple, second: tuple) -> float:
    """The stroke's length in display points."""
    try:
        p0 = axis.transData.transform(first)
        p1 = axis.transData.transform(second)
    except Exception:  # noqa: BLE001
        return 0.0
    return float(((float(p1[0]) - float(p0[0])) ** 2 + (float(p1[1]) - float(p0[1])) ** 2) ** 0.5)


def _artist_interval_marks(fig: Any, *, before_after: bool = False) -> dict[str, Any]:
    """Interval marks the artists actually draw; before/after connectors are not intervals.

    Phase 1i section 4.3: the line meanings come from what is drawn.  A
    two-point horizontal stroke is a confidence interval only when it is an
    interval stroke (forest, loadings, policy values), never when it is the
    connector between a before/after pair: the r2 x4college love figure drew 20
    connectors, the old detector counted them as intervals, and the note claimed
    "Horizontal lines are confidence intervals".  Caps are short strokes
    perpendicular to their interval and never set the orientation: the r2
    x4college forest figure drew horizontal intervals with vertical caps and
    the note called them vertical.
    """
    horizontal: list[float] = []
    vertical: list[float] = []
    for axis in _visible_axes(fig):
        segments: list[tuple[float, float, float, float]] = []

        def add_segment(segment: Any) -> None:
            try:
                first, second = segment[0], segment[1]
                segments.append(
                    (
                        float(first[0]),
                        float(first[1]),
                        float(second[0]),
                        float(second[1]),
                    )
                )
            except (TypeError, ValueError, IndexError):
                return

        # CI strokes drawn directly as short two-point data lines.
        for line in axis.lines:
            try:
                if line.get_transform() is not axis.transData:
                    continue
                data = line.get_xydata()
            except Exception:  # noqa: BLE001
                continue
            if data is None or len(data) != 2:
                continue
            add_segment(data)
        # Errorbar containers: each barline segment is an interval; caps are the
        # short perpendicular strokes and are separated below.
        for container in getattr(axis, "containers", []):
            members = getattr(container, "lines", None)
            if not isinstance(members, (list, tuple)):
                continue
            pending = list(members)
            while pending:
                member = pending.pop(0)
                if isinstance(member, (list, tuple)):
                    pending.extend(member)
                    continue
                getter = getattr(member, "get_segments", None)
                if getter is None:
                    continue
                try:
                    found = getter()
                except Exception:  # noqa: BLE001
                    continue
                for segment in found or ():
                    add_segment(segment)
        for x0, y0, x1, y1 in segments:
            if abs(x0 - x1) <= 1e-12 and abs(y0 - y1) > 1e-12:
                vertical.append(_display_length(axis, (x0, y0), (x1, y1)))
            elif abs(y0 - y1) <= 1e-12 and abs(x0 - x1) > 1e-9:
                if abs(x0 - y0) <= 1e-9 and abs(x1 - y1) <= 1e-9:
                    continue  # a diagonal reference line, not an interval
                horizontal.append(_display_length(axis, (x0, y0), (x1, y1)))
    horizontal_max = max(horizontal) if horizontal else 0.0
    vertical_max = max(vertical) if vertical else 0.0
    connectors = {"drawn": False, "count": 0, "orientation": None}
    if before_after and horizontal and vertical_max < 0.5 * horizontal_max:
        # Two stated states joined by horizontal strokes: connectors, not CIs.
        connectors = {"drawn": True, "count": len(horizontal), "orientation": "horizontal"}
        horizontal = []
        horizontal_max = 0.0
    if horizontal and horizontal_max >= vertical_max:
        orientation, count = "horizontal", len(horizontal)
    elif vertical:
        orientation, count = "vertical", len(vertical)
    else:
        return {
            "drawn": False,
            "count": 0,
            "orientation": None,
            "width_pt": None,
            "connectors": connectors,
        }
    return {
        "drawn": True,
        "count": count,
        "orientation": orientation,
        "width_pt": float(MIN_LINE_PT),
        "connectors": connectors,
    }


def _artist_bands(fig: Any) -> list[dict[str, Any]]:
    """Shaded spans that are actually drawn.

    A span (axvspan/axhspan) is a Rectangle whose transform blends data
    coordinates on one axis with axes-fraction coordinates on the other.  A
    bar is a pure-data Rectangle: a full-width bar must not be recorded as a
    shaded band (it once put a "shaded bands" sentence in a bar chart's note).
    """
    renderer = _ensure_renderer(fig)
    if renderer is None:
        return []
    bands: list[dict[str, Any]] = []
    for panel_index, axis in enumerate(_visible_axes(fig), start=1):
        for patch in getattr(axis, "patches", []):
            try:
                bbox = patch.get_bbox()
                box = patch.get_window_extent(renderer)
            except Exception:  # noqa: BLE001
                continue
            if bbox.width <= 0 or bbox.height <= 0:
                continue
            try:
                from matplotlib.transforms import BlendedGenericTransform
            except ImportError:  # pragma: no cover - very old matplotlib
                BlendedGenericTransform = None  # type: ignore[assignment]
            base_transform = getattr(patch.get_transform(), "_b", None)
            if BlendedGenericTransform is not None:
                # The patch's base artist transform is a blend for a span and
                # a plain data transform for a bar; this is exact.
                is_span = isinstance(base_transform, BlendedGenericTransform)
            else:
                # Fallback geometry check for a matplotlib without the
                # public blended-transform class.
                is_span = False
                try:
                    data_x = abs(
                        float(axis.transData.transform((float(bbox.x1), 0.0))[0])
                        - float(axis.transData.transform((float(bbox.x0), 0.0))[0])
                    )
                    data_y = abs(
                        float(axis.transData.transform((0.0, float(bbox.y1)))[1])
                        - float(axis.transData.transform((0.0, float(bbox.y0)))[1])
                    )
                    axes_x = abs(
                        float(axis.transAxes.transform((1.0, 0.0))[0])
                        - float(axis.transAxes.transform((0.0, 0.0))[0])
                    )
                    axes_y = abs(
                        float(axis.transAxes.transform((0.0, 1.0))[1])
                        - float(axis.transAxes.transform((0.0, 0.0))[1])
                    )
                except Exception:  # noqa: BLE001
                    continue
                tolerance = 1e-3
                is_span = abs(float(box.width) - data_x) <= tolerance and abs(
                    float(box.height) - axes_y
                ) <= tolerance
                is_span = is_span or (
                    abs(float(box.width) - axes_x) <= tolerance
                    and abs(float(box.height) - data_y) <= tolerance
                )
            if not is_span:
                continue
            try:
                data_y = abs(
                    float(axis.transData.transform((0.0, float(bbox.y1)))[1])
                    - float(axis.transData.transform((0.0, float(bbox.y0)))[1])
                )
                axes_y = abs(
                    float(axis.transAxes.transform((0.0, 1.0))[1])
                    - float(axis.transAxes.transform((0.0, 0.0))[1])
                )
            except Exception:  # noqa: BLE001
                data_y, axes_y = 0.0, 0.0
            vertical_span = abs(float(box.height) - axes_y) <= max(1e-3, 1e-6 * axes_y)
            horizontal_span = not vertical_span and abs(
                float(box.height) - data_y
            ) <= max(1e-3, 1e-6 * data_y)
            if not (vertical_span or horizontal_span):
                continue
            if vertical_span:
                lower, upper = sorted((float(bbox.x0), float(bbox.x1)))
                bands.append(
                    {
                        "label": "threshold",
                        "lower": lower,
                        "upper": upper,
                        "orientation": "vertical",
                        "panel": panel_index,
                    }
                )
            else:
                lower, upper = sorted((float(bbox.y0), float(bbox.y1)))
                bands.append(
                    {
                        "label": "threshold",
                        "lower": lower,
                        "upper": upper,
                        "orientation": "horizontal",
                        "panel": panel_index,
                    }
                )
    return bands


def _artist_legend_handles(fig: Any) -> list[str]:
    """The legend entries that are laid out on the figure."""
    labels: list[str] = []
    for legend in list(getattr(fig, "legends", None) or []):
        try:
            labels.extend(str(text.get_text()) for text in legend.get_texts())
        except Exception:  # noqa: BLE001
            continue
    for axis in _visible_axes(fig):
        legend = axis.get_legend()
        if legend is None:
            continue
        try:
            labels.extend(str(text.get_text()) for text in legend.get_texts())
        except Exception:  # noqa: BLE001
            continue
    if not labels:
        for axis in _visible_axes(fig):
            try:
                _handles, axis_labels = axis.get_legend_handles_labels()
            except Exception:  # noqa: BLE001
                continue
            labels.extend(str(label) for label in axis_labels if str(label).strip())
    seen: set[str] = set()
    unique: list[str] = []
    for label in labels:
        text = str(label).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return unique


def _artist_label_positions(fig: Any) -> list[dict[str, Any]]:
    """Every text artist actually placed on an axis, with its data position."""
    positions: list[dict[str, Any]] = []
    for panel_index, axis in enumerate(_visible_axes(fig), start=1):
        for text in getattr(axis, "texts", []):
            try:
                x, y = text.get_position()
                positions.append(
                    {
                        "text": str(text.get_text() or ""),
                        "x": float(x),
                        "y": float(y),
                        "panel": panel_index,
                    }
                )
            except (TypeError, ValueError):
                continue
    return positions


def _artist_before_after(fig: Any, legend_handles: Sequence[str]) -> bool:
    """Two drawn before/after states: panel titles, then legend handles."""
    titles = []
    for axis in _visible_axes(fig):
        for location in ("center", "left", "right"):
            try:
                titles.append(str(axis.get_title(loc=location) or "").lower())
            except TypeError:  # pragma: no cover - very old matplotlib
                titles.append(str(axis.get_title() or "").lower())
                break
    has_before = any("before" in title for title in titles)
    has_after = any("after" in title for title in titles)
    if has_before and has_after:
        return True
    names = " ".join(str(label).lower() for label in legend_handles)
    return "before" in names and "after" in names


def _artist_smoothed(fig: Any, kind: str) -> Optional[dict[str, Any]]:
    """Whether a smoothed summary curve is drawn (calibration's own claim)."""
    if kind != "calibration":
        return None
    for axis in _visible_axes(fig):
        for line in axis.lines:
            try:
                if line.get_transform() is not axis.transData:
                    continue
                data = line.get_xydata()
            except Exception:  # noqa: BLE001
                continue
            if data is None or len(data) < 20:
                continue
            if (_linestyle_style(line.get_linestyle()) or "solid") == "solid":
                return {"drawn": True, "style": "solid", "source": "artist"}
    return {"drawn": False, "style": None, "source": "artist"}


def _tree_leaf_states(rule: Any) -> list[dict[str, Any]]:
    """Leaf actions/values/ns the rule dict actually records, in draw order."""
    leaves: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if not isinstance(node, Mapping):
            return
        if node.get("leaf"):
            leaves.append(
                {
                    "action": node.get("action") or node.get("label"),
                    "value": node.get("value"),
                    "n": node.get("n"),
                }
            )
            return
        walk(node.get("left"))
        walk(node.get("right"))

    walk(rule)
    return leaves


def _hint_reference_lines(
    flat: Mapping[str, Any], hint: Mapping[str, Any]
) -> list[dict[str, Any]]:
    raw = hint.get("reference_lines")
    if isinstance(raw, (list, tuple)) and raw:
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    return _reference_lines_from_flat(flat)


def _line_hint_value(candidate: Mapping[str, Any]) -> Optional[float]:
    try:
        value = candidate.get("value")
    except AttributeError:
        return None
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _hint_style(candidate: Mapping[str, Any]) -> Optional[str]:
    return _style_word(candidate.get("style")) or _linestyle_style(candidate.get("style"))


def _match_reference_lines(
    drawn: Sequence[dict[str, Any]], described: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Role descriptions from the hint, facts from the artists.

    A description may cover a line drawn on several panels (the DIF thresholds
    are drawn once per facet), so matching is many-to-one: one described line
    can describe every drawn line with its style and value.  Each drawn line
    keeps its artist value/style/visibility.  A described line no artist draws
    is a conflict; a value/style the artists contradict is a conflict and the
    artists win.
    """
    merged: list[dict[str, Any]] = [dict(line) for line in drawn]
    conflicts: list[dict[str, Any]] = []
    matched_described: set[int] = set()
    for line in merged:
        match_index = None
        for candidate_index, candidate in enumerate(described):
            if _hint_style(candidate) == line["style"] and _data_equal(
                _line_hint_value(candidate), line.get("value")
            ):
                match_index = candidate_index
                break
        if match_index is None:
            for candidate_index, candidate in enumerate(described):
                if (
                    _hint_style(candidate) == line["style"]
                    and _line_hint_value(candidate) is None
                ):
                    match_index = candidate_index
                    break
        if match_index is None:
            for candidate_index, candidate in enumerate(described):
                if _line_hint_value(candidate) is not None and _data_equal(
                    _line_hint_value(candidate), line.get("value")
                ):
                    match_index = candidate_index
                    conflicts.append(
                        {
                            "field": "reference_lines",
                            "reason": "the description gives a line style the drawing does not use",
                            "artist": {"style": line["style"], "value": line.get("value")},
                            "description": dict(described[candidate_index]),
                        }
                    )
                    break
        if match_index is not None:
            matched_described.add(match_index)
            described_line = described[match_index]
            role = str(
                described_line.get("role") or described_line.get("label") or ""
            ).strip()
            if role:
                line["role"] = role
            line["role_source"] = "description"
        else:
            line["role"] = line.get("role") or (
                "chance" if line.get("orientation") == "diagonal" else "reference"
            )
            line["role_source"] = "artist"
    for candidate_index, candidate in enumerate(described):
        if candidate_index in matched_described:
            continue
        conflicts.append(
            {
                "field": "reference_lines",
                "reason": "the description names a reference line the figure does not draw",
                "description": dict(candidate),
            }
        )
    return merged, conflicts


def _merge_band_descriptions(
    drawn: Sequence[dict[str, Any]], described: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bands = [dict(band) for band in drawn]
    conflicts: list[dict[str, Any]] = []
    for band in bands:
        for candidate in described:
            if _data_equal(candidate.get("lower"), band.get("lower")) and _data_equal(
                candidate.get("upper"), band.get("upper")
            ):
                label = str(candidate.get("label") or "").strip()
                if label:
                    band["label"] = label
                break
    if described:
        # A described band is drawn once per panel; compare the unique ranges.
        drawn_ranges = sorted(
            {
                (round(float(band["lower"]), 6), round(float(band["upper"]), 6))
                for band in bands
            }
        )
        described_ranges = sorted(
            {
                (round(float(band["lower"]), 6), round(float(band["upper"]), 6))
                for band in described
            }
        )
        if drawn_ranges != described_ranges:
            conflicts.append(
                {
                    "field": "bands",
                    "reason": "the description names shaded bands the figure does not draw",
                    "artist": [list(item) for item in drawn_ranges],
                    "description": [list(item) for item in described_ranges],
                }
            )
    return bands, conflicts


def _merge_interval_marks(
    drawn: dict[str, Any], described: Optional[Mapping[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    merged = dict(drawn)
    conflicts: list[dict[str, Any]] = []
    if not isinstance(described, Mapping):
        merged.setdefault("level", None)
        merged.setdefault("width_pt", None)
        return merged, conflicts
    described_drawn = described.get("drawn")
    if described_drawn is not None and bool(described_drawn) != bool(drawn.get("drawn")):
        conflicts.append(
            {
                "field": "interval_marks",
                "reason": (
                    "the description says an interval is drawn but the drawing does not show one"
                    if described_drawn
                    else "the drawing shows an interval the description says is absent"
                ),
                "artist": bool(drawn.get("drawn")),
                "description": bool(described_drawn),
            }
        )
    described_orientation = described.get("orientation")
    if described_orientation and drawn.get("drawn"):
        if drawn.get("orientation") and described_orientation != drawn.get("orientation"):
            conflicts.append(
                {
                    "field": "interval_marks",
                    "reason": "the description gives an interval orientation the drawing does not use",
                    "artist": drawn.get("orientation"),
                    "description": described_orientation,
                }
            )
    merged["level"] = described.get("level")
    merged["width_pt"] = described.get(
        "width_pt", float(MIN_LINE_PT) if drawn.get("drawn") else None
    )
    return merged, conflicts


def _series_names(series: Any) -> list[str]:
    names: list[str] = []
    if isinstance(series, (list, tuple)):
        for item in series:
            if isinstance(item, Mapping):
                name = str(item.get("name") or "").strip()
            else:
                name = str(item or "").strip()
            if name:
                names.append(name)
    return names


def _merge_series(
    described: Sequence[str], legend_handles: Sequence[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Series names are the caller's description; legend handles are the fact."""
    conflicts: list[dict[str, Any]] = []
    if described and legend_handles:
        lowered_handles = [handle.lower() for handle in legend_handles]
        for name in described:
            if not any(name.lower() in handle for handle in lowered_handles):
                conflicts.append(
                    {
                        "field": "series",
                        "reason": "the description names a series that has no drawn legend entry",
                        "description": name,
                        "artist": list(legend_handles),
                    }
                )
    return [{"name": name, "source": "description"} for name in described], conflicts


def _merge_panels(
    kind: str,
    fig: Any,
    hint_panels: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Panel count is the artists'; wording is the description."""
    drawn = _panel_rows(fig, kind)
    conflicts: list[dict[str, Any]] = []
    described = [item for item in (hint_panels or []) if isinstance(item, Mapping)]
    if described and len(described) != len(drawn):
        conflicts.append(
            {
                "field": "panels",
                "reason": "the description names a different number of panels than the drawing has",
                "artist": len(drawn),
                "description": len(described),
            }
        )
    for index, panel in enumerate(drawn):
        if index < len(described):
            description = str(described[index].get("description") or "").strip()
            title = str(described[index].get("title") or "").strip()
            if description:
                panel["description"] = description
            if title and not panel.get("title"):
                panel["title_description"] = title
    return drawn, conflicts


def _merge_facets(
    hint_facets: Any,
    drawn_panels: Sequence[Mapping[str, Any]],
    legend_handles: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    facets: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    labels = [
        str(item.get("label") or "").strip()
        for item in (hint_facets or [])
        if isinstance(item, Mapping)
    ]
    evidence = " ".join(
        [str(panel.get("title") or "") for panel in drawn_panels] + list(legend_handles)
    ).lower()
    for label in labels:
        if not label:
            continue
        facets.append({"label": label})
        if evidence and label.lower() not in evidence:
            conflicts.append(
                {
                    "field": "facets",
                    "reason": "the description names a facet the drawing does not label",
                    "description": label,
                    "artist": evidence[:120],
                }
            )
    return facets, conflicts


def _record_encodings(
    kind: str,
    flat: Mapping[str, Any],
    values: Any,
    fig: Any,
    tick_labels: Sequence[Any] = (),
    hint: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build the canonical encodings record from what was actually drawn.

    Phase 1g section 4.1 reverses the 1f precedence: the artists decide every
    fact (which interval marks have non-zero length, which reference lines and
    shaded bands exist, which legend entries are drawn, where the labels sit,
    what the axis domains are).  The helper's hint is read only for
    descriptions -- a role noun, a confidence level, a panel's wording -- and
    every disagreement is recorded in encodings["conflicts"].
    """
    hint = dict(hint or {})
    drawn_refs = _artist_reference_lines(fig, kind)
    described_refs = _hint_reference_lines(flat, hint)
    merged_refs, ref_conflicts = _match_reference_lines(drawn_refs, described_refs)
    # A solid full-span line with no role description is a structural baseline
    # (the mirrored histogram's zero line), not a reference-line claim; do not
    # put it in the caption.  Described solid lines (and every dashed/dotted
    # line) stay.
    merged_refs = [
        line
        for line in merged_refs
        if not (line.get("role_source") == "artist" and line.get("style") == "solid")
    ]
    described_bands = hint.get("bands")
    if not described_bands:
        described_bands = _bands_from_flat(flat)
    described_bands = [
        dict(item) for item in (described_bands or []) if isinstance(item, Mapping)
    ]
    merged_bands, band_conflicts = _merge_band_descriptions(
        _artist_bands(fig), described_bands
    )
    described_interval = hint.get("interval_marks")
    if not isinstance(described_interval, Mapping):
        described_interval = _interval_marks_from_flat(flat, values)
    # Section 4.3: the line meanings are read from the drawing.  The before/after
    # state is needed first, because a horizontal stroke that joins a before and
    # an after point is a connector, not a confidence interval (r2 x4college
    # Figure 1).
    legend_handles = _artist_legend_handles(fig)
    artist_before_after = _artist_before_after(fig, legend_handles)
    merged_interval, interval_conflicts = _merge_interval_marks(
        _artist_interval_marks(fig, before_after=artist_before_after), described_interval
    )
    connectors_state = merged_interval.pop("connectors", {
        "drawn": False, "count": 0, "orientation": None
    })
    if hint.get("series"):
        # An explicit series description is a claim about drawn legend
        # entries; a legend that does not carry it is a conflict.
        described_series = _series_names(hint.get("series"))
        merged_series, series_conflicts = _merge_series(
            described_series, legend_handles
        )
    else:
        # The row/tick labels are data labels, not legend claims.
        merged_series = _series_from_flat(flat, tick_labels)
        series_conflicts = []
    merged_panels, panel_conflicts = _merge_panels(kind, fig, hint.get("panels"))
    panel_layout = str(
        (merged_panels[0].get("layout") if merged_panels else "")
        or _panel_layout([axis for axis in getattr(fig, "axes", []) if axis.get_visible()])[0]
    )
    merged_facets, facet_conflicts = _merge_facets(
        hint.get("facets"), merged_panels, legend_handles
    )
    conflicts = (
        ref_conflicts
        + band_conflicts
        + interval_conflicts
        + series_conflicts
        + panel_conflicts
        + facet_conflicts
    )
    if "before_after" in hint and bool(hint["before_after"]) != artist_before_after:
        conflicts.append(
            {
                "field": "before_after",
                "reason": (
                    "the description says before and after but the drawing does not "
                    "show two stated states"
                ),
                "artist": artist_before_after,
                "description": bool(hint["before_after"]),
            }
        )
    artist_smoothed = _artist_smoothed(fig, kind)
    if artist_smoothed is not None:
        described_smoothed = hint.get("smoothed")
        if not isinstance(described_smoothed, Mapping):
            described_smoothed = _smoothed_state(flat)
        if bool(described_smoothed.get("drawn")) != bool(artist_smoothed.get("drawn")):
            conflicts.append(
                {
                    "field": "smoothed",
                    "reason": "the description names a smoothed line the drawing does not show",
                    "artist": bool(artist_smoothed.get("drawn")),
                    "description": bool(described_smoothed.get("drawn")),
                }
            )
        merged_smoothed = artist_smoothed
        if described_smoothed.get("style"):
            merged_smoothed["style_description"] = described_smoothed.get("style")
    else:
        merged_smoothed = dict(hint.get("smoothed") or _smoothed_state(flat))
    described_thresholds = hint.get("thresholds")
    artist_thresholds = sorted(
        {
            round(float(line["value"]), 9)
            for line in merged_refs
            if line.get("value") is not None
            and (
                "threshold" in str(line.get("role") or "").lower()
                or str(line.get("role") or "") == "reference"
            )
        }
    )
    if isinstance(described_thresholds, (list, tuple)):
        described_values = sorted({round(float(item), 9) for item in described_thresholds})
        if described_values and described_values != artist_thresholds:
            conflicts.append(
                {
                    "field": "thresholds",
                    "reason": "the description gives threshold values the drawing does not place",
                    "artist": artist_thresholds,
                    "description": described_values,
                }
            )
    # Phase 1i round 2 (psy_els Figure 1): a single-series curve draws no
    # legend, but the drawn series name is recorded in legend_handles so the
    # title-series / series-claim rules can read what is drawn; legend_drawn
    # tells the page checks whether a legend is actually visible (the P4
    # one-entry rule only fires when it is).
    legend_actually_drawn = bool(
        list(getattr(fig, "legends", None) or [])
        or any(axis.get_legend() is not None for axis in _visible_axes(fig))
    )
    recorded_legend_handles = legend_handles
    encodings: dict[str, Any] = {
        "schema": ENCODINGS_SCHEMA,
        "kind": kind,
        "panels": merged_panels,
        "series": merged_series,
        "legend_handles": recorded_legend_handles,
        "reference_lines": merged_refs,
        "bands": merged_bands,
        "interval_marks": merged_interval,
        "connectors": connectors_state,
        "facets": merged_facets,
        "groups": [
            dict(item) for item in (hint.get("groups") or []) if isinstance(item, Mapping)
        ],
        "axis_domains": _axis_domains(fig),
        "panel_layout": panel_layout,
        "legend_drawn": legend_actually_drawn,
        "marks": _mark_types(fig),
        "smoothed": merged_smoothed,
        "before_after": artist_before_after,
        "label_positions": _artist_label_positions(fig),
    }
    if kind == "policy_tree":
        leaves = _tree_leaf_states(values if isinstance(values, Mapping) else {})
        encodings["leaf_values_recorded"] = any(
            leaf.get("value") is not None for leaf in leaves
        )
        encodings["leaf_ns_recorded"] = any(
            leaf.get("n") is not None for leaf in leaves
        )
        encodings["node_positions"] = list(encodings["label_positions"])
    for line in encodings["reference_lines"]:
        line["visible"] = _reference_line_visible(line, encodings)
    if artist_thresholds:
        encodings["thresholds"] = artist_thresholds
    for extra in (
        "calibration",
        "provenance",
        "histogram",
        "threshold_rule",
        "mode",
        "truncated",
        "facet_ns",
        "partition_n",
        "calibration_series",
        "prediction_scale",
    ):
        if extra in hint:
            encodings[extra] = hint[extra]
        elif extra in flat:
            encodings[extra] = flat[extra]
    # missing_intervals is a DATA fact: derive it from the recorded rows and
    # treat a disagreeing hint as a conflict, never as evidence.
    values_missing = _missing_intervals_from_values(values)
    hint_missing = hint.get("missing_intervals")
    if values_missing is not None:
        if hint_missing is not None and bool(hint_missing) != bool(values_missing):
            conflicts.append(
                {
                    "field": "missing_intervals",
                    "reason": "the description claims missing intervals the plotted rows do not bear out",
                    "artist": bool(values_missing),
                    "description": bool(hint_missing),
                }
            )
        if values_missing:
            encodings["missing_intervals"] = True
    elif hint_missing:
        encodings["missing_intervals"] = True
    elif _missing_intervals_state(kind, flat):
        encodings["missing_intervals"] = True
    # A figure whose rows record no interval at all says "none was drawn"; the
    # helper may not claim an interval the data never recorded.
    if not (encodings.get("interval_marks") or {}).get("drawn") and _no_intervals_in_values(values):
        encodings["no_intervals_recorded"] = True
    if "histogram" not in encodings and _histogram_state(fig):
        encodings["histogram"] = True
    # Section 4.2 (H23): record whether the axes hold every plotted point and
    # interval, measured from the drawn artists after the final layout.
    encodings["data_fit"] = _data_fit_audit(fig)
    if conflicts:
        encodings["conflicts"] = conflicts
    return encodings


def _missing_intervals_from_values(values: Any) -> Optional[bool]:
    """Rows the analysis recorded without an interval (a data fact)."""
    rows: list[Mapping[str, Any]] = []
    if isinstance(values, list):
        rows = [item for item in values if isinstance(item, Mapping)]
    elif isinstance(values, Mapping):
        for key in ("items", "rows", "bins"):
            candidate = values.get(key)
            if isinstance(candidate, list):
                rows = [item for item in candidate if isinstance(item, Mapping)]
                break
    if not rows:
        return None
    has_interval = [
        row.get("ci_lower") is not None and row.get("ci_upper") is not None
        for row in rows
    ]
    # "Rows without an interval" is a claim about a MIXED table: a figure whose
    # analysis recorded no interval for any row says "no interval was drawn".
    return any(has_interval) and not all(has_interval)


def _no_intervals_in_values(values: Any) -> bool:
    """True when every recorded row lacks a confidence interval (a data fact).

    Section 4.2 / H20: the ho_pred smoke cell's calibration table recorded
    per-bin rates with no intervals.  That is a different sentence from the
    mixed-table case: no interval was recorded at all, so none is drawn.
    """
    rows: list[Mapping[str, Any]] = []
    if isinstance(values, list):
        rows = [item for item in values if isinstance(item, Mapping)]
    elif isinstance(values, Mapping):
        for key in ("items", "rows", "bins"):
            candidate = values.get(key)
            if isinstance(candidate, list):
                rows = [item for item in candidate if isinstance(item, Mapping)]
                break
    if not rows:
        return False
    return not any(
        row.get("ci_lower") is not None and row.get("ci_upper") is not None
        for row in rows
    )


def _smoothed_state(flat: Mapping[str, Any]) -> dict[str, Any]:
    raw = flat.get("smoothed")
    if raw is None:
        return {"drawn": False, "style": None}
    text = str(raw).lower()
    if any(word in text for word in _NOT_DRAWN_WORDS):
        return {"drawn": False, "style": None}
    return {"drawn": True, "style": _style_word(text) or "solid"}


def _missing_intervals_state(kind: str, flat: Mapping[str, Any]) -> bool:
    text = _flatten_text(flat).lower()
    return "recorded no confidence interval" in text or "missing interval" in text


def _histogram_state(fig: Any) -> bool:
    axes = [axis for axis in getattr(fig, "axes", []) if axis.get_visible()]
    return any(axis.patches for axis in axes) and any(
        any(line.get_linestyle() in ("None", " ") for line in axis.lines) for axis in axes
    )


def _before_after_state(
    encodings: Mapping[str, Any], flat: Mapping[str, Any]
) -> bool:
    for panel in encodings.get("panels") or []:
        text = str(panel.get("title") or "").lower()
        if "before" in text or "after" in text:
            return True
    for series in encodings.get("series") or []:
        text = str(series.get("name") or "").lower()
        if "before" in text and "after" in text:
            return True
    names = " ".join(str(series.get("name") or "").lower() for series in encodings.get("series") or [])
    if "before" in names and "after" in names:
        return True
    text = _flatten_text(flat).lower()
    if ("before" in text and "after" in text) and ("adjustment" in text or "trim" in text):
        return True
    return False


_TITLES_BY_KIND = {
    "forest": "Forest Plot of Effect Estimates",
    "love": "Standardized Mean Differences Before and After Adjustment",
    "overlap": "Distribution of Estimated Propensity Scores by Group",
    "overlap_before_after": "Propensity Score Distribution Before and After Trimming",
    "calibration": "Calibration of Predicted Probabilities",
    "roc_pr": "ROC and Precision-Recall Curves",
    "attribution": "Feature Attribution",
    "partial_dependence": "Partial Dependence of Predicted Probabilities",
    "psychometric_info": "Test Information and Conditional Standard Error",
    "loadings": "Standardized Factor Loadings With Confidence Intervals",
    "dif": "Differential Item Functioning Effect Sizes",
    "policy_values": "Estimated Policy Values With Confidence Intervals",
    "policy_tree": "Learned Treatment Rule",
}


def _title_from_encodings(kind: str, encodings: Mapping[str, Any]) -> str:
    title_kind = kind
    if kind == "overlap" and encodings.get("before_after") and len(encodings.get("panels") or []) >= 2:
        title_kind = "overlap_before_after"
    title = _TITLES_BY_KIND.get(title_kind) or _TITLES_BY_KIND.get(kind) or kind.replace("_", " ").title()
    if kind == "psychometric_info":
        # Section 4.2 (H23): the title names only the curve that is drawn.  The
        # 1g smoke CAL Figure 2 was titled "Test Information and Conditional
        # Standard Error" while only the information curve existed.
        mode = str(encodings.get("mode") or "").lower()
        if mode == "se":
            title = "Conditional Standard Error of Measurement"
        elif mode == "information":
            title = "Test Information"
    if (
        kind in ("policy_values", "loadings")
        and not (encodings.get("interval_marks") or {}).get("drawn")
    ):
        # A title may name only what the drawing contains: no intervals drawn,
        # no "With Confidence Intervals" in the title.
        title = title.replace(" With Confidence Intervals", "")
    if kind == "dif" and encodings.get("facets"):
        labels = [str(facet.get("label") or "") for facet in encodings["facets"]]
        labels = [label for label in labels if label]
        if labels:
            title = "Differential Item Functioning Effect Sizes by " + " and ".join(labels)
    return title


_LEAD_BY_KIND = {
    "overlap": "Bars show the distribution of estimated propensity scores for each group.",
    "forest": "Points are point estimates.",
    "love": "Points show standardized mean differences before and after adjustment.",
    "loadings": "Points are standardized loadings.",
    "attribution": "Bars show mean absolute SHAP values in log-odds units.",
    "dif": "Points are DIF effect sizes by item.",
    "policy_values": "Points are estimated policy values.",
    # Section 4.3: the lead is generated from what the leaves actually record
    # (see _note_from_encodings); this default is only the no-leaf-facts text.
    "policy_tree": "Each internal node gives a split on a named covariate; leaves give the recommended action.",
    "calibration": "Points show the observed outcome proportion within bins of predicted risk.",
    "partial_dependence": "Each panel shows the partial dependence of the predicted probability on one feature.",
    "psychometric_info": "Curves show the test information across the latent trait.",
    "roc_pr": "Curves show discrimination and precision-recall by model.",
}


def _role_phrase(role: Any) -> str:
    """The registry's complete noun phrase for a reference-line role (4.5)."""
    key = str(role or "").strip().lower()
    if key in REFERENCE_ROLE_PHRASES:
        return REFERENCE_ROLE_PHRASES[key]
    for token, phrase in REFERENCE_ROLE_PHRASES.items():
        if token and token in key:
            return phrase
    text = key or "reference"
    return text if text.startswith(("a ", "the ")) else "the " + text


def _reference_line_sentences(reference_lines: Sequence[Mapping[str, Any]]) -> list[str]:
    """One sentence per (style, role), never one per drawn line (I18).

    Two thresholds with the same role are one plural sentence; the role is the
    registry's noun phrase, so the sentence never reads "marks the no
    difference".
    """
    grouped: dict[tuple[str, str], int] = {}
    for line in reference_lines:
        if line.get("visible") is False:
            continue
        style = str(line.get("style") or "")
        role = str(line.get("role") or "reference")
        grouped[(style, role)] = grouped.get((style, role), 0) + 1
    sentences: list[str] = []
    for (style, role), count in grouped.items():
        adjective = (style + " ") if style else ""
        noun = "lines" if count > 1 else "line"
        verb = "mark" if count > 1 else "marks"
        sentences.append(
            "The " + adjective + noun + " " + verb + " " + _role_phrase(role) + "."
        )
    return sentences


def _join_names(names: Sequence[str]) -> str:
    if len(names) <= 1:
        return names[0] if names else ""
    if len(names) == 2:
        return names[0] + " and " + names[1]
    return ", ".join(names[:-1]) + ", and " + names[-1]


def _series_names_from_encodings(encodings: Mapping[str, Any]) -> list[str]:
    return [
        str(item.get("name"))
        for item in (encodings.get("series") or [])
        if isinstance(item, Mapping) and item.get("name")
    ]


def _reader_estimator_label(text: Any) -> str:
    """The method-registry name of one estimator, never the M id (section 4.2)."""
    raw = str(text or "").strip()
    if _METHOD_PREFIX_RE.match(raw) and any(
        kw in raw.lower()
        for kw in ("did", "difference-in-differences", "gap-in-gaps", "composition-adjusted", "ml heterogeneity")
    ):
        return _normalise_model_phrase(raw)
    producer = _reader_label_producer()
    if producer is not None:
        try:
            label = producer.estimator_label(method_name=raw)
            if label:
                return str(label)
        except Exception:  # noqa: BLE001 - presentation must not fail the helper
            pass
    prefix = _METHOD_PREFIX_RE.match(raw)
    if prefix:
        label = _METHOD_DISPLAY.get(prefix.group(1))
        if label:
            return label
    return _normalise_model_phrase(raw)


def _estimator_names(encodings: Mapping[str, Any]) -> list[str]:
    """The estimator names a forest figure draws, as reader words (section 4.5)."""
    names: list[str] = []
    for raw in _series_names_from_encodings(encodings):
        name = _reader_estimator_label(raw)
        if name and name not in names:
            names.append(name)
    return names


def _model_phrase_from_encodings(
    kind: str, encodings: Mapping[str, Any], model: str
) -> str:
    """4.3/4.5: "Model:" names every model the figure shows, not one of them."""
    if kind == "forest":
        estimators = _estimator_names(encodings)
        if len(estimators) > 1:
            return _join_names(estimators)
    names = _series_names_from_encodings(encodings)
    if kind in ("roc_pr",) and len(names) > 1:
        return _join_names(names)
    return display_model_name(model) if model else "the fitted model"


def _note_from_encodings(
    kind: str,
    encodings: Mapping[str, Any],
    *,
    model: str,
    sample: str,
    n: int,
    partition: Optional[str],
) -> str:
    """The APA note, generated from recorded elements only (section 4.3)."""
    parts: list[str] = []
    lead = _LEAD_BY_KIND.get(kind)
    calibration_encodings = encodings.get("calibration") or {}
    probability_scale = str(
        encodings.get("prediction_scale")
        or calibration_encodings.get("prediction_scale")
        or ""
    ).strip().lower()
    if kind == "calibration" and probability_scale:
        # Section 4.4: the note names the probability series the bins come from.
        # The analysis_helpers pipeline records "calibrated"; the fallbacks pass
        # "raw" when they recompute bins from the recorded raw predictions, and
        # then the note says so and never presents the calibrated model's
        # intercept/slope as the drawing (the r2 ho_pred note did).
        if probability_scale == "raw":
            # Section 4.4: a raw value appears only labelled raw.  The calibrated
            # series is the default the pipeline records, so it needs no prose
            # label (the sidecar's prediction_scale records it either way).
            lead = (
                "Raw (uncalibrated) predicted probabilities. Points show the observed "
                "outcome proportion within bins of the raw predicted probabilities."
            )
    if kind == "policy_tree":
        # Section 4.3: the note may promise only what the leaves record.
        if encodings.get("leaf_values_recorded") and encodings.get("leaf_ns_recorded"):
            lead = (
                "Each internal node gives a split on a named covariate; leaves give "
                "the recommended action, its estimated value and n."
            )
        elif encodings.get("leaf_values_recorded"):
            lead = (
                "Each internal node gives a split on a named covariate; leaves give "
                "the recommended action and its estimated value."
            )
        elif encodings.get("leaf_ns_recorded"):
            lead = (
                "Each internal node gives a split on a named covariate; leaves give "
                "the recommended action and n."
            )
        else:
            lead = (
                "Each internal node gives a split on a named covariate; leaves give "
                "the recommended action."
            )
    if kind == "psychometric_info":
        # The lead names the quantity actually drawn, like the title.
        mode = str(encodings.get("mode") or "").lower()
        if mode == "information_and_se":
            lead = (
                "The first curve shows the test information across the latent trait; the second, "
                "on a second y-axis, shows the conditional standard error of measurement it "
                "implies (one over the square root of the information)."
            )
        else:
            lead = (
                "The curve shows the conditional standard error of measurement across the latent trait."
                if mode == "se"
                else "The curve shows the test information across the latent trait."
            )
    if lead:
        parts.append(lead)
    panels = encodings.get("panels") or []
    facets = encodings.get("facets") or []
    layout = str(encodings.get("panel_layout") or "")
    first_word, second_word = _panel_position_words(layout)
    if facets:
        # A faceted figure is described by its facets (below), never by a
        # left/right panel sentence: the 1g smoke INV Figure 2 stacked two
        # facets and called them left and right (section 4.2, H23).
        pass
    elif kind == "policy_values" and len(panels) >= 2:
        descriptions = [
            str(panel.get("description") or "").strip() for panel in panels[:2]
        ]
        if all(descriptions):
            parts.append(
                "The " + first_word + " panel shows "
                + descriptions[0].rstrip(".")
                + "; the " + second_word + " panel shows "
                + descriptions[1].rstrip(".")
                + "."
            )
    elif len(panels) >= 2 and all(panel.get("description") for panel in panels[:2]):
        parts.append(
            "The " + first_word + " panel shows "
            + str(panels[0]["description"]).rstrip(".")
            + "; the " + second_word + " panel shows "
            + str(panels[1]["description"]).rstrip(".")
            + "."
        )
    interval = encodings.get("interval_marks") or {}
    if interval.get("drawn"):
        level = interval.get("level")
        style = str(interval.get("orientation") or "")
        prefix = (
            "Horizontal"
            if style == "horizontal"
            else "Vertical"
            if style == "vertical"
            else "Error"
        )
        bars = " lines are " if style in ("horizontal", "vertical") else " bars show "
        parts.append(
            prefix + bars + (str(level) + "% " if level else "") + "confidence intervals."
        )
    connectors = encodings.get("connectors") or {}
    if connectors.get("drawn"):
        orientation = (
            "Horizontal" if str(connectors.get("orientation")) == "horizontal" else "Vertical"
        )
        parts.append(
            orientation + " lines connect each variable's before and after values."
        )
    truncated = encodings.get("truncated") or {}
    if truncated.get("shown") and truncated.get("total"):
        parts.append(
            "The figure shows the "
            + str(int(truncated["shown"]))
            + " covariates with the "
            + str(truncated.get("selection") or "largest recorded values")
            + " (of "
            + str(int(truncated["total"]))
            + " recorded)."
        )
    parts.extend(
        _reference_line_sentences(list(encodings.get("reference_lines") or []))
    )
    rule = encodings.get("threshold_rule") or {}
    if rule.get("flag") is not None and rule.get("large") is not None:
        parts.append(
            "The flagging rule is "
            + str(rule.get("label") or "the effect size")
            + " >= "
            + bounded_number(rule["flag"])
            + " to flag and >= "
            + bounded_number(rule["large"])
            + " for a large effect."
        )
    bands = encodings.get("bands") or []
    if bands:
        ordered = sorted(
            bands, key=lambda band: float(band.get("lower") or 0.0)
        )
        labels: list[str] = []
        for band in ordered:
            label = str(band.get("label") or "flagging").lower()
            if label not in labels:
                labels.append(label)
        parts.append("Shaded bands mark the " + " and ".join(labels) + " ranges.")
    facets = encodings.get("facets") or []
    if facets:
        labels = [str(facet.get("label") or "") for facet in facets]
        labels = [label for label in labels if label]
        parts.append(
            "Each facet shows one grouping variable"
            + (": " + ", ".join(labels) if labels else "")
            + "."
        )
    smoothed = encodings.get("smoothed") or {}
    if smoothed.get("drawn"):
        parts.append("The solid line is a smoothed summary of the binned rates.")
    calibration = encodings.get("calibration") or {}
    if calibration.get("intercept") is not None and calibration.get("slope") is not None:
        if probability_scale == "raw":
            # The plotted points are raw; the calibrated numbers are a different
            # series and sit in the text/table, not in this drawing's note.
            parts.append(
                "The calibrated model's recorded intercept and slope are reported in the "
                "text; they are not the plotted series."
            )
        else:
            parts.append(
                "Calibration intercept = "
                + bounded_number(calibration["intercept"])
                + " and slope = "
                + bounded_number(calibration["slope"])
                + "."
            )
    if (
        encodings.get("no_intervals_recorded")
        and not (encodings.get("connectors") or {}).get("drawn")
        and kind in (
            "calibration",
            "loadings",
            "policy_values",
            "dif",
            "forest",
            "love",
        )
    ):
        # The caption describes the drawing: no interval is claimed, and the
        # reader is told why (the analysis recorded none).
        if kind == "calibration":
            parts.append(
                "The analysis recorded no confidence intervals for the bins, so none are drawn."
            )
        elif kind == "loadings":
            parts.append(
                "The analysis recorded no confidence intervals for the loadings, so none are drawn."
            )
        elif kind == "policy_values":
            parts.append(
                "The analysis recorded no confidence intervals for the policy values, so none are drawn."
            )
        else:
            parts.append(
                "The analysis recorded no confidence intervals for these values, so none are drawn."
            )
    elif encodings.get("missing_intervals"):
        parts.append(
            "Rows without an interval are values for which the analysis recorded no confidence interval."
        )
    series = encodings.get("series") or []
    if kind in ("roc_pr", "psychometric_info") and series:
        names = [
            str(item.get("name"))
            for item in series
            if isinstance(item, Mapping) and item.get("name") and len(str(item.get("name"))) < 60
        ]
        # One curve is named by the title/lead; "Curves are shown for X" over a
        # single curve is the CAL Figure 2 caption defect (section 4.2, H23).
        if names and (len(names) > 1 or kind == "roc_pr"):
            parts.append("Curves are shown for " + ", ".join(names) + ".")
    model_phrase = _model_phrase_from_encodings(kind, encodings, model)
    sample_phrase = _sample_phrase(sample, partition)
    if kind == "dif" and (encodings.get("facet_ns") or {}):
        # Section 4.3: a faceted figure's n is the n of each partition plotted,
        # never the analytic sample's n (the r2 psy_hsls note said n = 19,125
        # while the facets analysed 18,472 and 7,694).
        facet_ns_map = encodings.get("facet_ns") or {}
        facet_bits = ", ".join(
            str(label) + " (n = " + format(int(value), ",") + ")"
            for label, value in facet_ns_map.items()
        )
        if len(facet_ns_map) == 1:
            parts.append(
                "Model: " + model_phrase + "; partition: " + facet_bits + "."
            )
        else:
            parts.append(
                "Model: "
                + model_phrase
                + "; the facets analyse separate partitions: "
                + facet_bits
                + "."
            )
        return " ".join(parts)
    if kind == "dif" and encodings.get("facets"):
        # Without recorded per-facet n the note does not print the analytic
        # sample's n as if it were the plotted partition's.
        parts.append(
            "Model: "
            + model_phrase
            + "; sample: "
            + _sample_phrase(sample, partition)
            + ". Each facet analyses its grouping variable's partition."
        )
        return " ".join(parts)
    if kind == "attribution":
        # Section 4.3: the n from the partition plotted.  When the attribution
        # rows are a subsample, the note says so and gives the partition's size;
        # it never calls the subsample the partition's n (the r2 paired and
        # ho_pred notes said "held-out test split (n = 1,000)").
        partition_n = encodings.get("partition_n")
        n_text = format(int(n), ",")
        if partition_n and int(partition_n) > int(n):
            parts.append(
                "Model: "
                + model_phrase
                + "; sample: "
                + sample_phrase
                + "; the attribution is computed on a random subsample of "
                + n_text
                + " of the "
                + format(int(partition_n), ",")
                + " test rows."
            )
        else:
            parts.append(
                "Model: "
                + model_phrase
                + "; sample: "
                + sample_phrase
                + "; the attribution is computed on "
                + n_text
                + " test rows."
            )
        return " ".join(parts)
    # A forest figure draws one row per estimator; the note names the series it
    # draws instead of claiming a single fitted model (r2 x4college Figure 3).
    sentence_label = (
        "Estimators"
        if kind == "forest" and len(_estimator_names(encodings)) > 1
        else "Model"
    )
    parts.append(
        sentence_label
        + ": "
        + model_phrase
        + "; sample: "
        + sample_phrase
        + " (n = "
        + format(int(n), ",")
        + ")."
    )
    return " ".join(parts)


def _has_interval_evidence(encodings: Mapping[str, Any]) -> bool:
    return bool((encodings.get("interval_marks") or {}).get("drawn"))


_LEGACY_PANELS: dict[str, list[dict[str, Any]]] = {
    "roc_pr": [
        {
            "index": 1,
            "title": "Receiver operating characteristic",
            "description": "receiver operating characteristic curves",
        },
        {
            "index": 2,
            "title": "Precision-recall",
            "description": "precision-recall curves",
        },
    ],
    "calibration": [
        {
            "index": 1,
            "title": "Calibration",
            "description": "calibration of the predicted probabilities",
        },
        {
            "index": 2,
            "title": "Distribution of predicted probabilities",
            "description": "the distribution of predicted probabilities",
        },
    ],
}


def infer_encodings_from_sidecar(sidecar: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct the canonical encodings record for a legacy 1e sidecar.

    The 1e helpers recorded flat descriptive encodings; this maps them onto the
    canonical schema so the release check can audit a legacy figure too. It is
    deliberately conservative: it asserts a panel count only where the certified
    helper's own construction fixes it, and it never invents an interval, a
    band or a reference line that the sidecar did not record.
    """
    sidecar = sidecar if isinstance(sidecar, Mapping) else {}
    flat = sidecar.get("encodings")
    flat = dict(flat) if isinstance(flat, Mapping) else {}
    kind = str(sidecar.get("kind") or "")
    values = sidecar.get("values")
    panels = [dict(panel) for panel in _LEGACY_PANELS.get(kind, [])]
    if kind == "partial_dependence" and isinstance(values, Mapping):
        panel_map = values.get("panels")
        if isinstance(panel_map, Mapping) and panel_map:
            panels = [
                {"index": index + 1, "title": str(name), "description": str(name)}
                for index, name in enumerate(panel_map)
            ]
    if not panels:
        panels = [{"index": 1, "title": "", "description": ""}]
    rows: list[Mapping[str, Any]] = []
    if isinstance(values, list):
        rows = [row for row in values if isinstance(row, Mapping)]
    elif isinstance(values, Mapping):
        for key in ("items", "rows", "bins", "facets"):
            candidate = values.get(key)
            if isinstance(candidate, list):
                rows = [row for row in candidate if isinstance(row, Mapping)]
                break
            if isinstance(candidate, Mapping):
                for member in candidate.values():
                    if isinstance(member, list):
                        rows.extend(row for row in member if isinstance(row, Mapping))
                break
    interval = _interval_marks_from_flat(flat, values)
    series = _series_from_flat(flat, sidecar.get("tick_labels") or [])
    encodings: dict[str, Any] = {
        "schema": "phase1f-encodings-legacy-inferred",
        "kind": kind,
        "panels": panels,
        "series": series,
        "reference_lines": _reference_lines_from_flat(flat),
        "bands": _bands_from_flat(flat),
        "interval_marks": interval,
        "facets": [],
        "groups": [],
        "axis_domains": {},
        "marks": [],
        "smoothed": _smoothed_state(flat),
        "histogram": kind in ("calibration", "overlap"),
        "missing_intervals": any(
            row.get("ci_lower") is None and row.get("ci_upper") is None for row in rows
        ),
        "before_after": _before_after_state({"panels": panels, "series": series}, flat),
    }
    for line in encodings["reference_lines"]:
        line["visible"] = True
    return encodings


def caption_encoding_mismatches(
    title: str, note: str, encodings: Optional[Mapping[str, Any]]
) -> list[str]:
    """Section 4.3: every element a caption names must be recorded as drawn.

    Used twice: by the helper before it writes the sidecar (a caption it would
    not have generated is refused) and by the release check
    figure_caption_encoding_mismatch on the final caption.
    """
    if not isinstance(encodings, Mapping) or not encodings:
        return []
    text = (str(title or "") + ". " + str(note or "")).strip()
    if not text:
        return []
    problems: list[str] = []
    lowered = text.lower()
    # A sentence that says the analysis recorded NO interval is a statement
    # about absence, not a claim that one is drawn; scan the remaining
    # sentences for interval words (H20 calibration without intervals).
    _absent_interval_re = re.compile(
        r"no confidence interval|recorded no confidence interval|none (?:is|are) drawn|without (?:a |an )?confidence interval"
    )
    _interval_claim_text = " ".join(
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", lowered)
        if not _absent_interval_re.search(sentence)
    )
    if (
        any(word in _interval_claim_text for word in _INTERVAL_WORDS)
        and not _has_interval_evidence(encodings)
    ):
        problems.append(
            "the caption names confidence intervals but the sidecar records no interval marks"
        )
    if re.search(r"before\s+and\s+after", lowered) and not encodings.get("before_after"):
        problems.append(
            "the caption says before and after but the sidecar records a single panel/series state"
        )
    panels = encodings.get("panels") or []
    if re.search(r"\b(?:left|right)\s+panel\b", lowered) and len(panels) < 2:
        problems.append(
            "the caption names left/right panels but the sidecar records "
            + str(len(panels))
            + " panel(s)"
        )
    layout = str(encodings.get("panel_layout") or "")
    if re.search(r"\b(?:left|right)\s+panel\b", lowered) and layout in ("stacked", "grid"):
        problems.append(
            "the caption names left/right panels but the recorded axes are " + layout
        )
    if re.search(r"\b(?:upper|lower|top|bottom)\s+panel\b", lowered) and layout == "side_by_side":
        problems.append(
            "the caption names upper/lower panels but the recorded axes are side by side"
        )
    two_panel = re.search(r"\btwo\s+panels\b", lowered)
    if two_panel and len(panels) != 2:
        problems.append("the caption says two panels but the sidecar records " + str(len(panels)))
    if str(encodings.get("kind") or "") == "psychometric_info":
        # Sections 4.2/4.3: a title or note may name only the curve drawn.  The
        # 1g smoke CAL Figure 2 named conditional standard error while the
        # drawing held test information only.
        mode = str(encodings.get("mode") or "").lower()
        if mode == "information" and re.search(r"conditional standard error|standard error of measurement", lowered):
            problems.append(
                "the caption names conditional standard error but the sidecar records only the test-information curve"
            )
        if mode == "se" and re.search(r"test information", lowered):
            problems.append(
                "the caption names test information but the sidecar records only the conditional-standard-error curve"
            )
    references = list(encodings.get("reference_lines") or [])
    # The smoothed-curve sentence is not a reference-line claim; it has its own
    # rule below.
    style_text = " ".join(
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", lowered)
        if "smoothed" not in sentence
    )
    for style in ("dashed", "dotted", "solid"):
        if style in style_text and re.search(style + r"[^.]{0,60}?\bline", style_text):
            if not any(line.get("style") == style for line in references):
                problems.append(
                    "the caption says a " + style + " line but the sidecar records no "
                    + style + " reference line"
                )
    if re.search(r"\bbounds?\b", lowered):
        bounds = [line for line in references if "bound" in str(line.get("role") or "")]
        if not bounds:
            problems.append("the caption names bounds but the sidecar records no bound line")
        elif any(line.get("visible") is False for line in bounds):
            problems.append("the caption names bounds that the sidecar records outside the axis range")
    if any(word in lowered for word in _BAND_WORDS) and re.search(r"\bbands?\b", lowered):
        if not encodings.get("bands"):
            problems.append("the caption names bands but the sidecar records no bands")
    if "diagonal" in lowered:
        if not any("calibration" in str(line.get("role") or "") or "chance" in str(line.get("role") or "") for line in references):
            problems.append("the caption names a diagonal line but the sidecar records no diagonal")
    if "smoothed" in lowered and not (encodings.get("smoothed") or {}).get("drawn"):
        problems.append("the caption names a smoothed line but the sidecar records none was drawn")
    if "base rate" in lowered:
        if not any("base rate" in str(line.get("role") or "") for line in references):
            problems.append("the caption names a base-rate line but the sidecar records none")
    if re.search(r"\bfacets?\b", lowered) and not encodings.get("facets"):
        problems.append("the caption names facets but the sidecar records one panel")
    if re.search(r"\bhistogram\b", lowered) and not encodings.get("histogram"):
        problems.append("the caption names a histogram but the sidecar records none was drawn")
    if re.search(
        r"\bno confidence interval\b|recorded no confidence interval|none (?:is|are) drawn",
        lowered,
    ) and not (
        encodings.get("missing_intervals")
        or encodings.get("no_intervals_recorded")
        or not _has_interval_evidence(encodings)
    ):
        problems.append(
            "the caption says an interval was not recorded but the sidecar records intervals for every row"
        )
    return problems


def bounded_number(value: Any, digits: int = 2) -> str:
    """APA number for a statistic bounded by 1: no leading zero (.79, 1.00).

    "formatted by type" (H17): a discrimination statistic cannot exceed 1, so
    APA drops the leading zero; an estimate that can exceed 1 keeps it.
    """
    number = float(value)
    text = format(number, "." + str(int(digits)) + "f")
    if 0 < number < 1 and text.startswith("0."):
        return text[1:]
    if -1 < number < 0 and text.startswith("-0."):
        return "-" + text[2:]
    return text


def _segment_hits_box(x0: float, y0: float, x1: float, y1: float, box: Any) -> bool:
    """Liang-Barsky segment/AABB intersection in display coordinates."""
    left, right = float(box.x0), float(box.x1)
    bottom, top = float(box.y0), float(box.y1)
    dx, dy = x1 - x0, y1 - y0
    p = (-dx, dx, -dy, dy)
    q = (x0 - left, right - x0, y0 - bottom, top - y0)
    u1, u2 = 0.0, 1.0
    for index in range(4):
        if abs(p[index]) < 1e-12:
            if q[index] < 0:
                return False
            continue
        ratio = q[index] / p[index]
        if p[index] < 0:
            u1 = max(u1, ratio)
        else:
            u2 = min(u2, ratio)
        if u1 > u2:
            return False
    return True


def _line_hits_box(line: Any, box: Any, renderer: Any) -> bool:
    try:
        points = line.get_xydata()
        if points is None or len(points) == 0:
            return False
        display = line.get_transform().transform(points)
    except Exception:  # noqa: BLE001
        return False
    if len(display) < 2:
        x, y = display[0]
        return box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1
    for index in range(len(display) - 1):
        x0, y0 = display[index]
        x1, y1 = display[index + 1]
        if _segment_hits_box(float(x0), float(y0), float(x1), float(y1), box):
            return True
    return False


def _background_patch(patch: Any, axis: Any, renderer: Any) -> bool:
    """A full-height/full-width span is a background, not drawn data."""
    try:
        box = patch.get_window_extent(renderer)
        axes_box = axis.get_window_extent(renderer)
    except Exception:  # noqa: BLE001
        return False
    if axes_box.width <= 0 or axes_box.height <= 0:
        return False
    return (
        box.height >= 0.85 * axes_box.height
        or box.width >= 0.85 * axes_box.width
    )


#: A label pair overlaps when the smaller box is covered by more than this
#: fraction, and a label sits on a mark when a stroked line crosses it.
_LABEL_OVERLAP_RATIO = 0.02


def _axis_frame_labels(axis: Any) -> list[Any]:
    """The axis labels and tick labels a legend can run over (section 4.2).

    The 1g smoke DRP Figure 2 put the figure legend on the x-axis label and the
    recorded audit still said 0 collisions: the audit only looked at
    axis.texts, never at the axis label or the tick labels.
    """
    labels: list[Any] = []
    for artist in (
        getattr(getattr(axis, "xaxis", None), "label", None),
        getattr(getattr(axis, "yaxis", None), "label", None),
        getattr(axis, "title", None),
    ):
        if artist is not None:
            labels.append(artist)
    for tick_axis in (getattr(axis, "xaxis", None), getattr(axis, "yaxis", None)):
        if tick_axis is None:
            continue
        try:
            labels.extend(list(tick_axis.get_ticklabels()))
        except Exception:  # noqa: BLE001
            continue
    return [label for label in labels if str(getattr(label, "get_text", lambda: "")() or "").strip()]


def _box_ratio(first: Any, second: Any) -> float:
    try:
        overlap = first.intersection(first, second)
    except Exception:  # noqa: BLE001
        return 0.0
    if overlap is None:
        return 0.0
    area = float(overlap.width) * float(overlap.height)
    smaller = min(
        float(first.width) * float(first.height),
        float(second.width) * float(second.height),
    )
    if smaller <= 0:
        return 0.0
    return area / smaller


def _opaque_label(text: Any) -> bool:
    """A label drawn over its own opaque box hides the marks beneath it."""
    try:
        patch = text.get_bbox_patch()
    except Exception:  # noqa: BLE001
        return False
    if patch is None:
        return False
    try:
        facecolor = patch.get_facecolor()
    except Exception:  # noqa: BLE001
        return False
    if not facecolor:
        return False
    alpha = float(facecolor[3]) if len(facecolor) > 3 else 1.0
    return alpha >= 0.99


def _in_view_tick_labels(axis: Any) -> list[Any]:
    """Tick labels whose tick lies inside the view limits (drawn labels only).

    matplotlib keeps tick-label artists for locator positions outside the
    current limits; those are not drawn and must not be audited as cut off
    (the r2 psy_hsls DIF rebuild kept a pre-limit 0.06 tick label inactive).
    """
    labels: list[Any] = []
    for tick_axis, limits in (
        (getattr(axis, "xaxis", None), axis.get_xlim()),
        (getattr(axis, "yaxis", None), axis.get_ylim()),
    ):
        if tick_axis is None:
            continue
        low, high = (min(limits), max(limits))
        try:
            ticks = list(tick_axis.get_major_ticks())
        except Exception:  # noqa: BLE001
            continue
        for tick in ticks:
            label = getattr(tick, "label1", None)
            if label is None:
                continue
            try:
                location = float(tick.get_loc())
            except (TypeError, ValueError):
                continue
            if not (low - 1e-12 <= location <= high + 1e-12):
                continue
            if str(label.get_text() or "").strip():
                labels.append(label)
    return labels


def _all_text_artists(fig: Any) -> list[Any]:
    """Every text artist placed on the figure, including titles and tick labels.

    Section 4.3: the canvas-bounds audit must check every text artist, not only
    axis.texts (the r2 psy_hsls DIF x-axis label was cut off at the figure's
    right edge and the old audit never looked at it).
    """
    artists: list[Any] = []
    for axis in _visible_axes(fig):
        artists.extend(list(getattr(axis, "texts", [])))
        artists.extend(_in_view_tick_labels(axis))
        for frame_label in (
            getattr(getattr(axis, "xaxis", None), "label", None),
            getattr(getattr(axis, "yaxis", None), "label", None),
            getattr(axis, "title", None),
        ):
            if frame_label is not None:
                artists.append(frame_label)
        legend = axis.get_legend()
        if legend is not None:
            artists.extend(list(legend.get_texts()))
    for legend in list(getattr(fig, "legends", None) or []):
        artists.extend(list(legend.get_texts()))
    artists.extend(list(getattr(fig, "texts", [])))
    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is not None:
        artists.append(suptitle)
    return [
        artist
        for artist in artists
        if str(getattr(artist, "get_text", lambda: "")() or "").strip()
    ]


def _artist_text_outside_canvas(artist: Any, renderer: Any, canvas: Any, margin: float) -> bool:
    try:
        box = artist.get_window_extent(renderer)
    except Exception:  # noqa: BLE001
        return False
    return (
        float(box.x0) < float(canvas.x0) - margin
        or float(box.x1) > float(canvas.x1) + margin
        or float(box.y0) < float(canvas.y0) - margin
        or float(box.y1) > float(canvas.y1) + margin
    )


def _collision_audit(fig: Any) -> dict[str, Any]:
    """Section 4.2/4.4: every drawn label sits clear of the other elements.

    Runs on the rendered artists, after the final layout, so it audits what was
    drawn.  The audit is recorded as ''checked'' whenever a renderer exists --
    a figure with no legend still has label geometry to check (the 1f audit
    reported checked: false for the 18 legend-less figures, I9).  It checks:

    * a legend against bars, lines and labels;
    * an annotation against bars and lines (unless its own opaque box hides
      them);
    * a label against another label (the ITR policy tree's overlapping leaves,
      I16).

    Background spans (shaded bands) are not data marks: a legend or label over
    a band collides with nothing.
    """
    collisions: list[dict[str, Any]] = []
    renderer = _ensure_renderer(fig)
    if renderer is None:
        return {"checked": False, "collisions": [], "reason": "no renderer"}
    axes = _visible_axes(fig)
    checked_legends = 0
    checked_texts = 0
    for axis in axes:
        panel = str(axis.get_title() or "")
        patch_boxes: list[Any] = []
        for patch in axis.patches:
            if _background_patch(patch, axis, renderer):
                continue
            try:
                patch_boxes.append(patch.get_window_extent(renderer))
            except Exception:  # noqa: BLE001
                continue
        try:
            text_boxes = [
                (text, text.get_window_extent(renderer)) for text in axis.texts
            ]
        except Exception:  # noqa: BLE001
            text_boxes = []
        # -- legend against the drawn marks and labels ----------------------
        legend = axis.get_legend()
        if legend is not None:
            checked_legends += 1
            try:
                legend_box = legend.get_window_extent(renderer)
            except Exception:  # noqa: BLE001
                legend_box = None
            if legend_box is not None:
                hit = False
                for box in patch_boxes:
                    if _box_ratio(legend_box, box) > _LABEL_OVERLAP_RATIO:
                        collisions.append(
                            {"element": "legend", "against": "bar", "panel": panel}
                        )
                        hit = True
                        break
                if not hit:
                    for line in axis.lines:
                        try:
                            if _line_hits_box(line, legend_box, renderer):
                                collisions.append(
                                    {
                                        "element": "legend",
                                        "against": "line",
                                        "panel": panel,
                                    }
                                )
                                hit = True
                                break
                        except Exception:  # noqa: BLE001
                            continue
                if not hit:
                    for _text, box in text_boxes:
                        if _box_ratio(legend_box, box) > _LABEL_OVERLAP_RATIO:
                            collisions.append(
                                {"element": "legend", "against": "label", "panel": panel}
                            )
                            break
                if not hit:
                    # Section 4.2 (H23): the legend is checked against the axis
                    # labels and the tick labels too.
                    for frame_label in _axis_frame_labels(axis):
                        try:
                            frame_box = frame_label.get_window_extent(renderer)
                        except Exception:  # noqa: BLE001
                            continue
                        if _box_ratio(legend_box, frame_box) <= _LABEL_OVERLAP_RATIO:
                            continue
                        against = (
                            "axis label"
                            if frame_label in (
                                getattr(getattr(axis, "xaxis", None), "label", None),
                                getattr(getattr(axis, "yaxis", None), "label", None),
                            )
                            else "tick label"
                        )
                        collisions.append(
                            {
                                "element": "legend",
                                "against": against,
                                "text": str(frame_label.get_text() or "")[:40],
                                "panel": panel,
                            }
                        )
                        break
        # -- labels against marks and against each other --------------------
        for index, (text, text_box) in enumerate(text_boxes):
            checked_texts += 1
            opaque = _opaque_label(text)
            hit = False
            if not opaque:
                for box in patch_boxes:
                    if _box_ratio(text_box, box) > _LABEL_OVERLAP_RATIO:
                        collisions.append(
                            {
                                "element": "label",
                                "text": str(text.get_text() or "")[:40],
                                "against": "bar",
                                "panel": panel,
                            }
                        )
                        hit = True
                        break
            if not hit and not opaque:
                for line in axis.lines:
                    try:
                        crossed = _line_hits_box(line, text_box, renderer)
                    except Exception:  # noqa: BLE001
                        continue
                    if crossed:
                        collisions.append(
                            {
                                "element": "label",
                                "text": str(text.get_text() or "")[:40],
                                "against": "line",
                                "panel": panel,
                            }
                        )
                        hit = True
                        break
            if hit:
                continue
            for other_text, other_box in text_boxes[index + 1:]:
                if (
                    str(text.get_text()) == str(other_text.get_text())
                    and _box_ratio(text_box, other_box) > 0.9
                ):
                    continue  # one glyph run emitted twice, not two labels
                if _box_ratio(text_box, other_box) > _LABEL_OVERLAP_RATIO:
                    collisions.append(
                        {
                            "element": "label",
                            "text": str(text.get_text() or "")[:40],
                            "against": "label",
                            "other": str(other_text.get_text() or "")[:40],
                            "panel": panel,
                        }
                    )
                    break
    # A figure-level legend lives in the reserved band below every axes, so it
    # cannot collide with the drawn data -- but it CAN land on a tick label or
    # an axis label, which is exactly the 1g smoke DRP Figure 2 case (the
    # recorded audit said 0 collisions because only axes legends were checked).
    figure_legends = list(getattr(fig, "legends", None) or [])
    for legend in figure_legends:
        try:
            legend_box = legend.get_window_extent(renderer)
        except Exception:  # noqa: BLE001
            continue
        hit = False
        for axis in axes:
            for frame_label in _axis_frame_labels(axis):
                try:
                    frame_box = frame_label.get_window_extent(renderer)
                except Exception:  # noqa: BLE001
                    continue
                if _box_ratio(legend_box, frame_box) <= _LABEL_OVERLAP_RATIO:
                    continue
                collisions.append(
                    {
                        "element": "legend",
                        "against": "axis label",
                        "text": str(frame_label.get_text() or "")[:40],
                        "panel": str(axis.get_title() or ""),
                    }
                )
                hit = True
                break
            if hit:
                break
        if hit:
            continue
        for axis in axes:
            for text in axis.texts:
                try:
                    text_box = text.get_window_extent(renderer)
                except Exception:  # noqa: BLE001
                    continue
                if _box_ratio(legend_box, text_box) > _LABEL_OVERLAP_RATIO:
                    collisions.append(
                        {
                            "element": "legend",
                            "against": "label",
                            "text": str(text.get_text() or "")[:40],
                            "panel": str(axis.get_title() or ""),
                        }
                    )
                    hit = True
                    break
            if hit:
                break
    # Section 4.3: nothing is cut off at the figure's edge.  Every text artist
    # (axis texts, titles, axis labels, tick labels, legend labels and figure
    # texts) is checked against the canvas, not just the ones the earlier passes
    # happened to touch: the r2 psy_hsls DIF x-axis label was clipped at the
    # figure's right edge and the old audit never looked at it.
    canvas = fig.bbox
    canvas_texts = _all_text_artists(fig)
    for artist in canvas_texts:
        if not _artist_text_outside_canvas(artist, renderer, canvas, 1.0):
            continue
        collisions.append(
            {
                "element": "text",
                "against": "canvas",
                "text": str(artist.get_text() or "")[:60],
            }
        )
    checked = True
    return {
        "checked": checked,
        "collisions": collisions,
        "n_axes": len(axes),
        "n_legends": checked_legends + len(figure_legends),
        "n_texts": checked_texts,
        "n_text_artists": len(canvas_texts),
        "canvas_checked": True,
    }
def _printed_numbers(
    kind: str, values: Any, n: int
) -> list[dict[str, Any]]:
    """The numbers a reader sees in the figure, with their source quantities.

    Section 4.2 (H23): one quantity, one source.  A legend AUC or an n printed
    on the figure must come from the same results.json key the table reports.
    The sidecar records the printed value and the quantity it claims, so the
    release check can compare it with results.json without OCR or prose.
    """
    numbers: list[dict[str, Any]] = [
        {"quantity": "n", "value": int(n), "text": format(int(n), ","), "precision": 0}
    ]
    # A figure legend prints no metric number (section 4.3): the performance
    # table owns AUC/PR-AUC/Brier, so there is no second source to disagree and
    # no legend AUC to record here.  The release check that compares a legend
    # AUC with results.json stays in force for any legacy sidecar.
    return numbers


def _finish(
    fig: Any,
    out_dir: str,
    *,
    figure_id: Any,
    kind: str,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any,
    n: Any,
    values: Any,
    tick_labels: Sequence[Any],
    encodings: Mapping[str, Any],
    binning: Any = None,
    caption_title: Optional[str] = None,
    caption_note: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
    encodings_hint: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Validate the contract, save the vector PDF, write the recorded sidecar.

    Phase 1f section 4.3: the canonical encodings record what was actually
    drawn; the APA title and note are generated from that record only. A
    caller-supplied title/note that names an element the record does not have
    is refused (recorded in the sidecar) and the generated one is used, so the
    helper can never ship the H16/H18 template defect.
    """
    apply_style()
    figure_id = _normalise_id(figure_id)
    model_text, model_source = _clean_model(model)
    estimand_text = _clean_estimand(estimand)
    sample_text = _normalise_sample_name(_clean_text(sample, "sample")) or "analytic sample"
    partition_text = _clean_text(partition, "partition", required=False) or None
    count = _as_count(n, "n")
    if values is None:
        raise PlotContractError(
            "values must be recorded; a figure whose plotted values are null cannot be released"
        )
    labels = _clean_labels(list(tick_labels or []), "tick label")
    if not labels:
        raise PlotContractError("tick_labels must record the plotted row/panel labels")
    # Phase 1g 4.1/4.2: lay out the final legend and attach a renderer BEFORE
    # the record is taken.  The record must describe the figure the reader
    # gets, and the collision audit must run on that same final layout.
    _finalise_legend_layout(fig)
    # A constrained layout executes on draw; draw once so the audit and the
    # saved PDF see the same layout (otherwise the audit measures pre-layout
    # geometry and reports clipped labels that the saved figure has fixed).
    if getattr(fig, "get_layout_engine", lambda: None)() is not None:
        try:
            fig.canvas.draw()
        except Exception:  # noqa: BLE001 - a layout failure must not lose the figure
            pass
    _ensure_renderer(fig)
    canonical = _record_encodings(
        kind, dict(encodings or {}), values, fig, labels, hint=encodings_hint
    )
    collision_audit = _collision_audit(fig)
    generated_title = title_case(_title_from_encodings(kind, canonical))
    generated_note = _note_from_encodings(
        kind,
        canonical,
        model=model_text,
        sample=sample_text,
        n=count,
        partition=partition_text,
    )
    title = title_case(caption_title) if caption_title else generated_title
    note = (
        re.sub(r"\s+", " ", str(caption_note or "")).strip()
        if caption_note is not None
        else generated_note
    )
    rejected_overrides: list[dict[str, Any]] = []
    problems = caption_encoding_mismatches(title, note, canonical)
    if problems:
        if caption_title is not None:
            rejected_overrides.append({"field": "title", "problems": problems})
        if caption_note is not None:
            rejected_overrides.append({"field": "note", "problems": problems})
        title = generated_title
        note = generated_note
        problems = caption_encoding_mismatches(title, note, canonical)
        if problems:
            raise PlotContractError(
                "the generated caption names an element the recorded encodings do "
                "not contain: " + "; ".join(problems)
            )
    if not title:
        raise PlotContractError("the APA title is empty")
    if looks_like_raw_code(title):
        raise PlotContractError(f"the APA title contains a raw code: {title!r}")
    if looks_like_raw_code(note):
        raise PlotContractError("the APA note contains a raw variable code; use registry labels")

    os.makedirs(str(out_dir), exist_ok=True)
    _finalise_legend_layout(fig)
    _check_figure_size(fig)
    figure_path = _figure_path(out_dir, figure_id)
    fig.savefig(figure_path, format="pdf", dpi=300)
    plt.close(fig)

    caption_plain = f"{title}. {note}".strip()
    sidecar: dict[str, Any] = {
        "schema_version": "2.0",
        "id": figure_id,
        "kind": kind,
        "file": os.path.basename(figure_path),
        "sidecar": os.path.basename(_sidecar_path(out_dir, figure_id)),
        "label": "fig:" + figure_id,
        "model": model_text,
        "model_key": model_source,
        "models": [item.get("name") for item in canonical.get("series") or [] if item.get("name")],
        "threshold": None,
        "title_in_image": False,
        "estimand": estimand_text,
        "sample": sample_text,
        "partition": partition_text,
        "n": count,
        "binning": binning,
        "values": values,
        "tick_labels": labels,
        "encodings": dict(encodings or {}),
        "encodings_v2": canonical,
        "collision_audit": collision_audit,
        "caption_override_rejected": rejected_overrides,
        "apa_title": title,
        "note": note,
        "caption": _latex_escape(caption_plain),
        "caption_plain": caption_plain,
        "printed_numbers": _printed_numbers(kind, values, count),
        "data_fit": dict(canonical.get("data_fit") or {}),
        "source": "plot_helpers",
        "recorded": bool(
            model_text
            and estimand_text
            and (sample_text or partition_text)
            and count
            and values is not None
        ),
    }
    if extra:
        for key, value in extra.items():
            sidecar[str(key)] = value
    with open(_sidecar_path(out_dir, figure_id), "w", encoding="utf-8") as handle:
        json.dump(sidecar, handle, indent=2, sort_keys=True, default=_json_default)
        handle.write("\n")
    return sidecar

def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def _downsample(
    x_values: Sequence[float], y_values: Sequence[float], limit: int = 101
) -> tuple[list[float], list[float]]:
    """Keep at most limit points so the sidecar records a traceable curve."""
    x = np.asarray(list(x_values), dtype=float)
    y = np.asarray(list(y_values), dtype=float)
    if x.size == 0:
        return [], []
    if x.size <= limit:
        return [float(v) for v in x], [float(v) for v in y]
    index = np.unique(np.linspace(0, x.size - 1, limit).round().astype(int))
    return [float(v) for v in x[index]], [float(v) for v in y[index]]


# ---------------------------------------------------------------------------
# Shared row normalisation and grouped axis labels
# ---------------------------------------------------------------------------


def _row_get(row: Mapping[str, Any], names: Sequence[str], *, required: bool = True) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    if required:
        raise PlotContractError(f"row is missing one of {list(names)}: {dict(row)!r}")
    return None


def _normalise_interval_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    label_keys: Sequence[str],
    estimate_keys: Sequence[str],
    ci_keys: Sequence[Sequence[str]],
    label_field: str,
    require_ci: bool = True,
) -> list[dict[str, Any]]:
    """Turn caller rows into {label, estimate, ci_lower, ci_upper, group, n}.

    require_ci=False lets a display record that the analysis did not store an
    interval (the point is still plotted, and the note says so) — never invents
    a confidence interval.
    """
    if not isinstance(rows, (list, tuple)) or not rows:
        raise PlotContractError("rows must be a non-empty list of mappings")
    cleaned: list[dict[str, Any]] = []
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise PlotContractError(f"row {raw!r} is not a mapping")
        label = _clean_text(_row_get(raw, label_keys), label_field)
        estimate = _as_float(_row_get(raw, estimate_keys), f"{label} estimate")
        lower = upper = None
        for pair in ci_keys:
            if all(key in raw and raw[key] is not None for key in pair):
                lower = _as_float(raw[pair[0]], f"{label} ci_lower")
                upper = _as_float(raw[pair[1]], f"{label} ci_upper")
                break
        if lower is None or upper is None:
            if require_ci:
                raise PlotContractError(f"row {label!r} has no confidence interval")
        elif lower > upper:
            raise PlotContractError(f"row {label!r} has ci_lower > ci_upper")
        group = _row_get(raw, ("group", "variable_label"), required=False)
        group = _clean_text(group, f"{label} group") if group else None
        n_row = _row_get(raw, ("n",), required=False)
        cleaned.append(
            {
                "label": label,
                "estimate": estimate,
                "ci_lower": lower,
                "ci_upper": upper,
                "group": group,
                "n": _as_count(n_row, f"{label} n") if n_row is not None else None,
            }
        )
    return cleaned


def _format_value_label(
    value: Any, *, digits: int = 2, bounded: bool = True
) -> str:
    """Round first, then decide the sign, so a negative zero never prints.

    Section 3.3's rule applied to the in-figure value label: the 1f ITR policy
    values figure printed "-0.00" for a value gain of -.0017, and an APA
    bounded statistic drops the leading zero (.77, not 0.77).
    """
    number = float(value)
    rounded = round(number, int(digits))
    if rounded == 0:
        rounded = 0.0
    text = format(rounded, "." + str(int(digits)) + "f")
    if bounded and rounded != 0 and abs(rounded) < 1:
        if text.startswith("-0."):
            return "-" + text[2:]
        if text.startswith("0."):
            return text[1:]
    return text


def _draw_interval_axis(
    ax: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    marker_color: str,
    x_label: str,
    reference: Optional[float],
    reference_label: str,
    group_headers: bool,
    annotate_values: bool = False,
    value_digits: int = 2,
    value_bounded: bool = True,
) -> list[float]:
    """Draw one interval row per entry; return the y positions actually used."""
    entries: list[dict[str, Any]] = []
    if group_headers and any(row.get("group") for row in rows):
        seen: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            group = row.get("group") or row["label"]
            seen.setdefault(group, []).append(row)
        for group, members in seen.items():
            if len(members) > 1:
                entries.append({"header": True, "label": group})
                for member in members:
                    entries.append({"header": False, "row": member, "label": "  " + member["label"]})
            else:
                member = members[0]
                entries.append({"header": False, "row": member, "label": member["label"]})
    else:
        for row in rows:
            entries.append({"header": False, "row": row, "label": row["label"]})

    total = len(entries)
    positions = list(reversed(range(total)))
    row_height = 0.30 if total > 8 else 0.34
    used: list[float] = []
    neg_anchors: list[float] = []
    pos_anchors: list[float] = []
    for entry, y in zip(entries, positions):
        if entry["header"]:
            continue
        row = entry["row"]
        if row.get("ci_lower") is not None and row.get("ci_upper") is not None:
            ax.plot(
                [row["ci_lower"], row["ci_upper"]],
                [y, y],
                color=OKABE_ITO["black"],
                linewidth=1.0,
                solid_capstyle="butt",
                zorder=2,
            )
            for cap in ("ci_lower", "ci_upper"):
                ax.plot(
                    [row[cap], row[cap]],
                    [y - 0.12, y + 0.12],
                    color=OKABE_ITO["black"],
                    linewidth=MIN_LINE_PT,
                    zorder=2,
                )
        ax.plot(
            [row["estimate"]],
            [y],
            marker="o",
            markersize=5.0,
            markerfacecolor=marker_color,
            markeredgecolor=OKABE_ITO["black"],
            markeredgewidth=MIN_LINE_PT,
            linestyle="None",
            zorder=3,
        )
        used.append(float(y))
        if annotate_values:
            # Put the value label beyond the interval so its glyphs are never
            # crossed by the stroked CI line or the vertical reference line.
            if (
                reference is not None
                and row.get("ci_lower") is not None
                and row.get("ci_upper") is not None
                and float(row["ci_lower"]) < float(reference)
                and float(row["ci_upper"]) <= float(reference)
            ):
                anchor_x = float(row["ci_lower"])
                neg_anchors.append(anchor_x)
                ax.annotate(
                    _format_value_label(
                        row["estimate"], digits=value_digits, bounded=value_bounded
                    ),
                    xy=(anchor_x, y),
                    xytext=(-4, 0),
                    textcoords="offset points",
                    va="center",
                    ha="right",
                    fontsize=FONT_ANNOT,
                )
            else:
                anchor_x = (
                    float(row["ci_upper"])
                    if row.get("ci_upper") is not None
                    else float(row["estimate"])
                )
                pos_anchors.append(anchor_x)
                ax.annotate(
                    _format_value_label(
                        row["estimate"], digits=value_digits, bounded=value_bounded
                    ),
                    xy=(anchor_x, y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left",
                    fontsize=FONT_ANNOT,
                )
    ax.set_yticks(positions)
    ax.set_yticklabels(
        [
            _wrap_axis_label(entry["label"].strip(), max_chars=30)
            if len(entry["label"].strip()) > 30
            else entry["label"]
            for entry in entries
        ],
        fontsize=FONT_TICK,
    )
    for tick, entry in zip(ax.get_yticklabels(), entries):
        tick.set_fontweight("bold" if entry["header"] else "normal")
    ax.set_ylim(-0.7, total - 0.3)
    # Section 4.3: a long axis label or tick label may not run off the canvas
    # (the fallback-built r2 ITR policy-values figure clipped both).
    ax.set_xlabel(_wrap_axis_label(x_label), fontsize=FONT_BASE)
    _style_axis(ax)
    if reference is not None:
        ax.axvline(reference, color=OKABE_ITO["vermillion"], linestyle="--", linewidth=MIN_LINE_PT, zorder=1)
        # Offset the label beside the line so its glyphs are not crossed by the
        # stroked reference line (the vendored collision audit catches that).
        ax.annotate(
            reference_label,
            xy=(reference, total - 0.55),
            xytext=(3, 0),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=FONT_ANNOT,
            color=OKABE_ITO["black"],
            clip_on=False,
        )
    if annotate_values and (neg_anchors or pos_anchors):
        lo_cur, hi_cur = ax.get_xlim()
        lo_final, hi_final = float(lo_cur), float(hi_cur)
        if hi_final > lo_final:
            if pos_anchors:
                max_pos = max(pos_anchors)
                hi_final = max(hi_final, (max_pos - 0.14 * lo_final) / 0.86)
            if neg_anchors:
                min_neg = min(neg_anchors)
                lo_final = min(lo_final, (min_neg - 0.18 * hi_final) / 0.82)
            if (lo_final, hi_final) != (float(lo_cur), float(hi_cur)):
                ax.set_xlim(lo_final, hi_final)
    return used


def _interval_height(rows: Sequence[Mapping[str, Any]], *, min_height: float = 2.6) -> float:
    groups = {row.get("group") or row["label"] for row in rows}
    extra_headers = sum(
        1 for group in groups if sum(1 for row in rows if (row.get("group") or row["label"]) == group) > 1
    )
    return min(MAX_HEIGHT - 0.2, max(min_height, 1.15 + 0.30 * (len(rows) + extra_headers)))


# ---------------------------------------------------------------------------
# 1. Forest plot
# ---------------------------------------------------------------------------


def forest_plot(
    rows: Sequence[Mapping[str, Any]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    x_label: str = "Standardized mean difference",
    reference: Optional[float] = 0.0,
    reference_label: str = "No difference",
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: Optional[float] = None,
    xlim: Optional[Sequence[float]] = None,
    annotate_values: bool = False,
) -> dict[str, Any]:
    """Forest plot: estimates with 95% CIs and a zero/none line.

    rows: list of {label, estimate, ci_lower, ci_upper, [group], [n]}.
    The figure is the key-result display for causal and ITR families; the rows
    are estimators or subgroups, never raw variable codes.
    """
    apply_style()
    clean_rows = _normalise_interval_rows(
        rows,
        label_keys=("label", "estimator", "subgroup", "method"),
        estimate_keys=("estimate", "point_estimate", "ate", "value"),
        ci_keys=(("ci_lower", "ci_upper"), ("lower", "upper")),
        label_field="row label",
    )
    # Section 4.2: an estimator row prints the method-registry name, never the
    # internal M id ("M1 regression-adjustment ..." -> "Regression adjustment").
    for row in clean_rows:
        if _METHOD_PREFIX_RE.match(str(row["label"])):
            row["label"] = _reader_estimator_label(row["label"])
    height = float(height) if height is not None else _interval_height(clean_rows)
    width, height = _figsize(width, height)
    fig, ax = plt.subplots(figsize=(width, height))
    _draw_interval_axis(
        ax,
        clean_rows,
        marker_color=OKABE_ITO["blue"],
        x_label=_clean_text(x_label, "x_label"),
        reference=reference,
        reference_label=reference_label,
        group_headers=True,
        annotate_values=annotate_values,
    )
    _apply_limits(ax, xlim=xlim)
    fig.tight_layout()
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="forest",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values=clean_rows,
        tick_labels=[row["label"] for row in clean_rows],
        encodings={
            "estimate_marker": {"shape": "circle", "color": OKABE_ITO["blue"]},
            "interval": "horizontal line, 95% confidence interval",
            "reference_line": {"value": reference, "style": "dashed", "label": reference_label},
        },
        caption_title=title,
        caption_note=note,
        extra={"reference": reference},
    )
    return sidecar


# ---------------------------------------------------------------------------
# 2. Love plot
# ---------------------------------------------------------------------------


def love_plot(
    rows: Sequence[Mapping[str, Any]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    x_label: str = "Absolute standardized mean difference",
    threshold: float = 0.1,
    top_n: Optional[int] = 20,
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: Optional[float] = None,
) -> dict[str, Any]:
    """Love plot: |SMD| before and after adjustment, sorted, dummy levels grouped.

    rows: list of {variable, level, smd_pre, [smd_post]}. variable and level are
    registry display labels. Variables are ordered by their largest pre-
    adjustment |SMD|; within a variable the dummy levels are grouped under the
    variable's label. top_n caps the main-text version (the appendix re-runs the
    helper with top_n=None).
    """
    apply_style()
    if not isinstance(rows, (list, tuple)) or not rows:
        raise PlotContractError("love_plot needs a non-empty list of rows")
    cleaned: list[dict[str, Any]] = []
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise PlotContractError(f"row {raw!r} is not a mapping")
        variable = _clean_text(_row_get(raw, ("variable", "variable_label")), "variable label")
        level = _clean_text(_row_get(raw, ("level", "level_label", "category")), f"{variable} level label")
        pre = abs(_as_float(_row_get(raw, ("smd_pre", "pre_smd", "smd_before")), f"{variable} pre SMD"))
        post_raw = _row_get(raw, ("smd_post", "post_smd", "smd_after"), required=False)
        post = abs(_as_float(post_raw, f"{variable} post SMD")) if post_raw is not None else None
        n_row = _row_get(raw, ("n",), required=False)
        cleaned.append(
            {
                "variable": variable,
                "level": level,
                "smd_pre_abs": pre,
                "smd_post_abs": post,
                "n": _as_count(n_row, f"{variable} n") if n_row is not None else None,
            }
        )
    variable_order: dict[str, float] = {}
    for row in cleaned:
        variable_order[row["variable"]] = max(variable_order.get(row["variable"], 0.0), row["smd_pre_abs"])
    ordered_variables = sorted(variable_order, key=lambda name: variable_order[name], reverse=True)
    total_rows = len(cleaned)
    truncated: Optional[dict[str, Any]] = None
    if top_n is not None:
        top_n = int(top_n)
        if top_n <= 0:
            raise PlotContractError("top_n must be positive or None")
        cleaned = sorted(cleaned, key=lambda row: row["smd_pre_abs"], reverse=True)[:top_n]
        ordered_variables = sorted(
            {row["variable"] for row in cleaned},
            key=lambda name: variable_order[name],
            reverse=True,
        )
        if len(cleaned) < total_rows:
            # Section 4.3: a note may not imply the figure prints every row when
            # the helper capped it.  The r2 x4college main-text love figure
            # dropped the School locale block by this cap while Table 1 printed
            # it; the note must say that the figure shows the largest rows.
            truncated = {
                "shown": len(cleaned),
                "total": total_rows,
                "selection": "largest pre-adjustment standardized mean differences",
            }

    entries: list[dict[str, Any]] = []
    for variable in ordered_variables:
        members = sorted(
            (row for row in cleaned if row["variable"] == variable),
            key=lambda row: row["smd_pre_abs"],
            reverse=True,
        )
        if len(members) > 1:
            entries.append({"header": True, "label": variable})
            for member in members:
                entries.append({"header": False, "row": member, "label": "  " + member["level"]})
        else:
            member = members[0]
            level = str(member["level"]).strip()
            var_clean = str(member["variable"]).strip()
            # A single-member variable whose level is "overall" is the variable
            # itself; printing "overall" for two different variables gives two
            # distinct rows one label (r2 x4college Figure 1).
            label = var_clean if level.lower() in _GENERIC_LEVEL_LABELS else level
            if label.lower() == var_clean.lower():
                label = var_clean
            elif (
                var_clean
                and var_clean.lower() not in label.lower()
                and label.lower() not in {"female", "male"}
            ):
                label = f"{var_clean}: {label}"
            entries.append({"header": False, "row": member, "label": label})
    # Section 4.3: two distinct rows never share one label; disambiguate ONLY
    # colliding row labels with a capped parenthetical variable name so the
    # first level of a multi-level variable is never overwritten.
    seen_labels: dict[str, int] = {}
    for entry in entries:
        if entry.get("header"):
            continue
        key_l = str(entry["label"]).strip().casefold()
        seen_labels[key_l] = seen_labels.get(key_l, 0) + 1
    if any(count > 1 for count in seen_labels.values()):
        assigned_labels: set[str] = {
            str(e["label"]).strip().casefold()
            for e in entries
            if not e.get("header")
            and seen_labels.get(str(e["label"]).strip().casefold(), 0) <= 1
        }
        for entry in entries:
            if entry.get("header"):
                continue
            raw_lbl = str(entry["label"])
            key_l = raw_lbl.strip().casefold()
            if seen_labels.get(key_l, 0) <= 1:
                continue
            variable = str(entry["row"]["variable"]).strip()
            v_disp = (variable[:21].rstrip() + "...") if len(variable) > 24 else variable
            cand_norm = f"{raw_lbl.strip()} ({v_disp})".casefold()
            if cand_norm in assigned_labels and len(variable) > 24:
                v_disp = f"{variable[:11].rstrip()}...{variable[-10:].lstrip()}"
                cand_norm = f"{raw_lbl.strip()} ({v_disp})".casefold()
            dup_idx = 2
            base_disp = v_disp
            while cand_norm in assigned_labels:
                v_disp = f"{base_disp} #{dup_idx}"
                cand_norm = f"{raw_lbl.strip()} ({v_disp})".casefold()
                dup_idx += 1
            assigned_labels.add(cand_norm)
            indent = "  " if raw_lbl.startswith("  ") else ""
            entry["label"] = f"{indent}{raw_lbl.strip()} ({v_disp})"

    total = len(entries)
    positions = list(reversed(range(total)))
    auto_height = MAX_HEIGHT if total > 26 else min(MAX_HEIGHT - 0.2, max(2.8, 1.15 + 0.30 * total))
    height = float(height) if height is not None else auto_height
    width, height = _figsize(width, height)
    fig, ax = plt.subplots(figsize=(width, height))
    for entry, y in zip(entries, positions):
        if entry["header"]:
            continue
        row = entry["row"]
        if row["smd_post_abs"] is not None:
            ax.plot(
                [row["smd_pre_abs"], row["smd_post_abs"]],
                [y, y],
                color=OKABE_ITO["grey"],
                linewidth=MIN_LINE_PT,
                zorder=1,
            )
            ax.plot(
                [row["smd_post_abs"]],
                [y],
                marker="s",
                markersize=4.5,
                markerfacecolor=OKABE_ITO["bluish_green"],
                markeredgecolor=OKABE_ITO["black"],
                markeredgewidth=MIN_LINE_PT,
                linestyle="None",
                zorder=3,
            )
        ax.plot(
            [row["smd_pre_abs"]],
            [y],
            marker="o",
            markersize=5.0,
            markerfacecolor="white",
            markeredgecolor=OKABE_ITO["blue"],
            markeredgewidth=1.0,
            linestyle="None",
            zorder=4,
        )
    ax.set_yticks(positions)
    # Phase 1i round 1 (ho_cau) & Batch 74 (Must 1): wrap long covariate labels
    # while keeping single-line rows at 56 chars when total > 26 so height=7.0 in
    # and FONT_TICK=8.0 pt produce zero vertical y-tick collisions.
    wrap_chars = 56 if total > 26 else 30
    ax.set_yticklabels(
        [_wrap_axis_label(entry["label"].strip(), max_chars=wrap_chars) for entry in entries],
        fontsize=FONT_TICK,
    )
    for tick, entry in zip(ax.get_yticklabels(), entries):
        tick.set_fontweight("bold" if entry["header"] else "normal")
    ax.set_ylim(-0.7, total - 0.3)
    ax.set_xlabel(_wrap_axis_label(_clean_text(x_label, "x_label")), fontsize=FONT_BASE)
    ax.axvline(threshold, color=OKABE_ITO["vermillion"], linestyle="--", linewidth=MIN_LINE_PT, zorder=1)
    ax.annotate(
        f"{threshold:g}",
        xy=(threshold, total - 0.55),
        xytext=(3, 0),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=FONT_ANNOT,
    )
    _style_axis(ax)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="None", markerfacecolor="white",
               markeredgecolor=OKABE_ITO["blue"], markeredgewidth=1.0, markersize=5,
               label="Before adjustment"),
        Line2D([], [], marker="s", linestyle="None", markerfacecolor=OKABE_ITO["bluish_green"],
               markeredgecolor=OKABE_ITO["black"], markersize=4.5, label="After adjustment"),
        Line2D([], [], linestyle="--", color=OKABE_ITO["vermillion"], linewidth=MIN_LINE_PT,
               label=f"{threshold:g} threshold"),
    ]
    _legend(ax, n_entries=len(handles), handles=handles, loc="lower right")
    fig.tight_layout()
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="love",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values=cleaned,
        tick_labels=[entry["label"] for entry in entries],
        encodings={
            "before_adjustment": {"shape": "open circle", "color": OKABE_ITO["blue"]},
            "after_adjustment": {"shape": "filled square", "color": OKABE_ITO["bluish_green"]},
            "threshold_line": {"value": threshold, "style": "dashed"},
            "truncated": truncated,
        },
        binning=None,
        caption_title=title,
        caption_note=note,
        extra={"threshold": threshold, "top_n": top_n},
    )
    return sidecar


# ---------------------------------------------------------------------------
# 3. Overlap plot
# ---------------------------------------------------------------------------


def overlap_plot(
    groups: Mapping[str, Sequence[float]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    x_label: str = "Estimated propensity score",
    trim_bounds: Sequence[float] = (),
    bins: int = 40,
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: float = 4.2,
    xlim: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Mirrored propensity-score distributions, before/after trimming (H16).

    groups: ordered mapping {display label: scores}. The first group's bars
    point up and the second group's point down, so the distributions never
    overlap as a translucent blob. When trimming actually removed observations
    the figure shows TWO panels (before and after trimming) and both trimming
    bounds lie inside the axis; when no observation was removed it shows ONE
    panel titled for what it draws (the distribution by group).
    """
    apply_style()
    if not isinstance(groups, Mapping) or len(groups) != 2:
        raise PlotContractError("overlap_plot needs exactly two groups (mapping label -> scores)")
    labels = [_clean_text(label, "group label") for label in groups]
    arrays: list[np.ndarray] = []
    for label in groups:
        values = np.asarray(list(groups[label]), dtype=float)
        if values.size == 0:
            raise PlotContractError(f"group {label!r} has no values")
        if not np.all(np.isfinite(values)):
            raise PlotContractError(f"group {label!r} contains non-finite values")
        arrays.append(values)
    bounds = [float(_as_float(bound, "trim bound")) for bound in trim_bounds]
    bounds = sorted(bounds)
    if len(bounds) not in (0, 2):
        raise PlotContractError("trim_bounds must be empty or a lower/upper pair")
    if len(bounds) == 2 and bounds[0] >= bounds[1]:
        raise PlotContractError("trim_bounds lower must be below upper")
    if len(bounds) == 2:
        inside = [values[(values >= bounds[0]) & (values <= bounds[1])] for values in arrays]
        trimmed = sum(values.size - kept.size for values, kept in zip(arrays, inside))
    else:
        inside = [values for values in arrays]
        trimmed = 0
    two_panels = bool(bounds) and trimmed > 0 and all(kept.size > 1 for kept in inside)
    combined = np.concatenate(arrays)
    low, high = float(combined.min()), float(combined.max())
    if bounds:
        low, high = min(low, bounds[0]), max(high, bounds[1])
    if high <= low:
        high = low + 1e-6
    span = high - low
    low, high = low - 0.02 * span, high + 0.02 * span
    if xlim is not None:
        low, high = float(xlim[0]), float(xlim[1])
    edges = np.linspace(low, high, int(bins) + 1)
    widths = np.diff(edges)
    colors = (OKABE_ITO["blue"], OKABE_ITO["vermillion"])

    def _draw(axis: Any, data: Sequence[np.ndarray], *, draw_bounds: bool) -> list[list[int]]:
        counts = [np.histogram(values, bins=edges)[0].astype(float) for values in data]
        axis.bar(
            edges[:-1], counts[0], width=widths, align="edge", color=colors[0],
            edgecolor=OKABE_ITO["black"], linewidth=MIN_LINE_PT, rasterized=True,
            label=labels[0],
        )
        axis.bar(
            edges[:-1], -counts[1], width=widths, align="edge", color=colors[1],
            edgecolor=OKABE_ITO["black"], linewidth=MIN_LINE_PT, rasterized=True,
            label=labels[1],
        )
        axis.axhline(0.0, color=OKABE_ITO["black"], linewidth=MIN_LINE_PT)
        if draw_bounds and bounds:
            for value in bounds:
                axis.axvline(value, color=OKABE_ITO["black"], linestyle="--", linewidth=1.0)
        from matplotlib.ticker import FuncFormatter

        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{abs(value):.0f}"))
        axis.set_xlabel(_clean_text(x_label, "x_label"), fontsize=FONT_BASE)
        axis.set_ylabel("Number of students", fontsize=FONT_BASE)
        axis.set_xlim(low, high)
        _style_axis(axis)
        return [[int(item) for item in row] for row in counts]

    panel_rows: list[dict[str, Any]] = []
    if two_panels:
        width, height = _figsize(width, float(height))
        fig, axes = plt.subplots(1, 2, figsize=(width, height), sharey=True)
        before_counts = _draw(axes[0], arrays, draw_bounds=True)
        after_counts = _draw(axes[1], inside, draw_bounds=True)
        axes[0].set_title("Before trimming", fontsize=FONT_BASE)
        axes[1].set_title("After trimming", fontsize=FONT_BASE)
        _legend(
            axes[0],
            n_entries=2,
            handles=[
                Patch(facecolor=colors[0], edgecolor=OKABE_ITO["black"], label=labels[0]),
                Patch(facecolor=colors[1], edgecolor=OKABE_ITO["black"], label=labels[1]),
            ],
            labels=labels,
        )
        panel_rows = [
            {
                "index": 1,
                "title": "Before trimming",
                "description": "the distribution of estimated propensity scores before trimming",
            },
            {
                "index": 2,
                "title": "After trimming",
                "description": "the distribution after dropping scores outside the trimming bounds",
            },
        ]
    else:
        width, height = _figsize(width, float(height))
        fig, ax = plt.subplots(figsize=(width, height))
        before_counts = _draw(ax, arrays, draw_bounds=bool(bounds))
        after_counts = None
        from matplotlib.patches import Patch as _Patch  # noqa: F401 - imported below too

        handles = [
            Patch(facecolor=colors[0], edgecolor=OKABE_ITO["black"], label=labels[0]),
            Patch(facecolor=colors[1], edgecolor=OKABE_ITO["black"], label=labels[1]),
        ]
        if bounds:
            from matplotlib.lines import Line2D

            handles.append(
                Line2D([], [], linestyle="--", color=OKABE_ITO["black"], linewidth=1.0, label="Trimming bounds")
            )
        _legend(ax, n_entries=len(handles), handles=handles, labels=[handle.get_label() for handle in handles])
        panel_rows = [
            {
                "index": 1,
                "title": "",
                "description": "the distribution of estimated propensity scores by group",
            }
        ]
    fig.tight_layout()
    hint = {
        "panels": panel_rows,
        "series": [{"name": label} for label in labels],
        "groups": [{"label": label} for label in labels],
        "reference_lines": [
            {"role": "trimming bounds", "style": "dashed", "value": value}
            for value in bounds
        ]
        if bounds
        else [],
        "interval_marks": {"drawn": False, "level": None, "orientation": None, "width_pt": None},
        "before_after": two_panels,
    }
    values_payload: dict[str, Any] = {
        "group_labels": labels,
        "bin_edges": [float(edge) for edge in edges],
        "counts": {
            labels[index]: before_counts[index] for index in range(2)
        },
        "group_n": {labels[index]: int(arrays[index].size) for index in range(2)},
        "trim_bounds": bounds,
        "trimmed_n": int(trimmed),
        "panels": "before_after" if two_panels else "distribution_by_group",
    }
    if two_panels and after_counts is not None:
        values_payload["counts_after"] = {
            labels[index]: after_counts[index] for index in range(2)
        }
        values_payload["group_n_after"] = {
            labels[index]: int(inside[index].size) for index in range(2)
        }
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="overlap",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values=values_payload,
        tick_labels=labels,
        encodings={
            "group_color": {labels[0]: colors[0], labels[1]: colors[1]},
            "orientation": {labels[0]: "up", labels[1]: "down"},
            "trim_bounds_style": "dashed vertical lines" if bounds else "no trimming bounds",
            "panels": "before and after trimming" if two_panels else "one panel, distribution by group",
        },
        binning={"scheme": "equal_width", "n_bins": int(bins)},
        caption_title=title,
        caption_note=note,
        encodings_hint=hint,
        extra={"trim_bounds": bounds, "trimmed_n": int(trimmed)},
    )
    return sidecar

# 4. Calibration plot
# ---------------------------------------------------------------------------


def calibration_plot(
    bins: Sequence[Mapping[str, Any]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    outcome_label: str = "the outcome",
    predictions: Optional[Sequence[float]] = None,
    histogram: Optional[Mapping[str, Sequence[float]]] = None,
    calibration_intercept: Optional[float] = None,
    calibration_slope: Optional[float] = None,
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: float = 4.8,
    xlim: Optional[Sequence[float]] = None,
    prediction_scale: str = "calibrated",
) -> dict[str, Any]:
    """Calibration plot at deciles of predicted risk, with CIs and a histogram.

    bins: {predicted, observed, n, ci_lower, ci_upper} per bin (deciles of
    predicted risk: equal-frequency, not equal-width, which is what left the 1d
    dropout calibration plot with one populated bin at a 4% base rate).
    The lower panel shows the distribution of predicted probabilities, and both
    axes are limited to the range of the predictions.
    """
    apply_style()
    scale = str(prediction_scale or "calibrated").strip().lower()
    if scale not in ("calibrated", "raw"):
        raise PlotContractError(
            "calibration_plot: prediction_scale must be calibrated or raw, got "
            + repr(prediction_scale)
        )
    if not isinstance(bins, (list, tuple)) or not bins:
        raise PlotContractError("calibration_plot needs a non-empty list of bins")
    clean_bins: list[dict[str, float]] = []
    for raw in bins:
        if not isinstance(raw, Mapping):
            raise PlotContractError(f"bin {raw!r} is not a mapping")
        predicted = _as_float(_row_get(raw, ("predicted", "mean_predicted", "predicted_mean")), "bin predicted")
        observed = _as_float(_row_get(raw, ("observed", "observed_rate")), "bin observed")
        count = _as_nonnegative_count(_row_get(raw, ("n", "count")), "bin n")
        # Section 4.2 / H20: a recorded interval is optional.  The ho_pred smoke
        # cell blocked its calibration figure because its analysis recorded per-bin
        # rates without intervals ("row is missing one of ['ci_lower','lower']");
        # the point is still honest without them and the note says none is drawn.
        lower = _opt_float(_row_get(raw, ("ci_lower", "lower"), required=False), "bin ci_lower")
        upper = _opt_float(_row_get(raw, ("ci_upper", "upper"), required=False), "bin ci_upper")
        if (lower is None) != (upper is None):
            raise PlotContractError(
                f"bin {predicted!r} records only one confidence-interval bound; record both or neither"
            )
        if not (-0.001 <= predicted <= 1.001 and -0.001 <= observed <= 1.001):
            raise PlotContractError("calibration probabilities must lie in [0, 1]")
        clean_bins.append(
            {
                "predicted": predicted,
                "observed": observed,
                "n": count,
                "ci_lower": lower,
                "ci_upper": upper,
            }
        )
    clean_bins.sort(key=lambda item: item["predicted"])
    populated = [item for item in clean_bins if item["n"] > 0]
    if not populated:
        raise PlotContractError("every calibration bin is empty; there is nothing to plot")

    width, height = _figsize(width, float(height))
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(2, 1, height_ratios=(3.0, 1.0), hspace=0.08)
    ax = fig.add_subplot(grid[0])
    ax_hist = fig.add_subplot(grid[1], sharex=ax)

    x_values = [item["predicted"] for item in populated]
    y_values = [item["observed"] for item in populated]
    interval_rows = [
        item for item in populated
        if item["ci_lower"] is not None and item["ci_upper"] is not None
    ]
    point_only_rows = [
        item for item in populated
        if item["ci_lower"] is None or item["ci_upper"] is None
    ]
    if interval_rows:
        lower_errors = [max(0.0, item["observed"] - item["ci_lower"]) for item in interval_rows]
        upper_errors = [max(0.0, item["ci_upper"] - item["observed"]) for item in interval_rows]
        ax.errorbar(
            [item["predicted"] for item in interval_rows],
            [item["observed"] for item in interval_rows],
            yerr=[lower_errors, upper_errors],
            fmt="o",
            color=OKABE_ITO["blue"],
            ecolor=OKABE_ITO["black"],
            elinewidth=MIN_LINE_PT,
            capsize=2.5,
            capthick=MIN_LINE_PT,
            markersize=5.0,
            markeredgewidth=MIN_LINE_PT,
            markeredgecolor=OKABE_ITO["black"],
            linestyle="None",
            rasterized=True,
            label="Observed",
            zorder=3,
        )
    if point_only_rows:
        # The analysis recorded no interval for these bins.  The point is still
        # the recorded rate, so it is drawn; only the interval is absent.
        ax.plot(
            [item["predicted"] for item in point_only_rows],
            [item["observed"] for item in point_only_rows],
            marker="o",
            markersize=5.0,
            markeredgewidth=MIN_LINE_PT,
            markeredgecolor=OKABE_ITO["black"],
            markerfacecolor=OKABE_ITO["blue"],
            linestyle="None",
            rasterized=True,
            label="Observed",
            zorder=3,
        )
    intervals_drawn = bool(interval_rows)
    low_x = min(x_values)
    high_x = max(x_values)
    if predictions is not None:
        prediction_array = np.asarray(list(predictions), dtype=float)
        if prediction_array.size == 0:
            raise PlotContractError("predictions is empty")
        low_x = min(low_x, float(np.min(prediction_array)))
        high_x = max(high_x, float(np.max(prediction_array)))
    if histogram is not None and "edges" in histogram:
        edges = np.asarray(list(histogram["edges"]), dtype=float)
        low_x = min(low_x, float(edges.min()))
        high_x = max(high_x, float(edges.max()))
    pad = max(0.01, 0.04 * (high_x - low_x))
    axes_min, axes_max = max(0.0, low_x - pad), min(1.0, high_x + pad)
    if xlim is not None:
        axes_min, axes_max = float(xlim[0]), float(xlim[1])
    if axes_max <= axes_min:
        raise PlotContractError("the prediction range is empty; calibration axes cannot be set")
    ax.plot(
        [axes_min, axes_max],
        [axes_min, axes_max],
        color=OKABE_ITO["grey"],
        linestyle=":",
        linewidth=1.0,
        zorder=1,
        label="Perfect calibration",
    )
    smoothed_drawn = False
    if len(populated) >= 3:
        try:
            from scipy.interpolate import PchipInterpolator

            interpolator = PchipInterpolator(x_values, y_values, extrapolate=False)
            grid_x = np.linspace(min(x_values), max(x_values), 200)
            grid_y = interpolator(grid_x)
            valid = np.isfinite(grid_y)
            ax.plot(
                grid_x[valid],
                grid_y[valid],
                color=OKABE_ITO["vermillion"],
                linewidth=1.0,
                zorder=2,
                label="Smoothed",
            )
            smoothed_drawn = True
        except Exception:  # noqa: BLE001 - plotting must not fail on an optional smoothing
            smoothed_drawn = False
    handles, labels = ax.get_legend_handles_labels()
    _legend(ax, n_entries=len(handles), handles=handles, labels=labels, loc="lower right")
    ax.set_ylabel("Observed outcome proportion", fontsize=FONT_BASE)
    ax.set_xlim(axes_min, axes_max)
    # Section 4.2 (H23): the y-axis holds every plotted point and interval.  The
    # 1g smoke DRP Figure 2 limited y to the predicted-x range, so the four
    # low-risk bins (observed .001-.041, their intervals below .007) were off the
    # plot (figure_data_clipped).  The limits now come from the observed rates
    # and the recorded intervals, never from the predicted range alone.
    y_low_candidates = [float(item["observed"]) for item in populated]
    y_high_candidates = [float(item["observed"]) for item in populated]
    for item in populated:
        if item["ci_lower"] is not None:
            y_low_candidates.append(float(item["ci_lower"]))
        if item["ci_upper"] is not None:
            y_high_candidates.append(float(item["ci_upper"]))
    y_data_low, y_data_high = min(y_low_candidates), max(y_high_candidates)
    y_span = max(0.0, y_data_high - y_data_low)
    y_pad = max(0.01, 0.06 * y_span)
    y_limit_low = max(0.0, min(axes_min, y_data_low) - y_pad)
    y_limit_high = min(1.0, max(axes_max, y_data_high) + y_pad)
    if y_limit_high <= y_limit_low:
        raise PlotContractError("the observed-rate range is empty; calibration axes cannot be set")
    ax.set_ylim(y_limit_low, y_limit_high)
    _style_axis(ax)
    plt.setp(ax.get_xticklabels(), visible=False)

    if predictions is not None:
        hist_counts, hist_edges = np.histogram(
            np.asarray(list(predictions), dtype=float), bins=40, range=(axes_min, axes_max)
        )
    elif isinstance(histogram, Mapping) and "edges" in histogram and "counts" in histogram:
        hist_counts = np.asarray(list(histogram["counts"]), dtype=float)
        hist_edges = np.asarray(list(histogram["edges"]), dtype=float)
    elif "prediction_histogram" in (bins[0] if isinstance(bins[0], Mapping) else {}):
        raise PlotContractError("pass predictions= or histogram= for the lower panel")
    else:
        hist_counts = np.asarray([item["n"] for item in clean_bins], dtype=float)
        hist_edges = np.asarray([min(x_values) - pad] + x_values, dtype=float)
        hist_edges = np.sort(np.unique(hist_edges))
    ax_hist.bar(
        hist_edges[:-1],
        hist_counts,
        width=np.diff(hist_edges),
        align="edge",
        color=OKABE_ITO["sky_blue"],
        edgecolor=OKABE_ITO["black"],
        linewidth=MIN_LINE_PT,
        rasterized=True,
    )
    ax_hist.set_xlabel(
        f"Predicted probability of {_clean_text(outcome_label, 'outcome_label')}",
        fontsize=FONT_BASE,
    )
    ax_hist.set_ylabel("Number of students", fontsize=FONT_BASE)
    ax_hist.set_xlim(axes_min, axes_max)
    _style_axis(ax_hist)
    fig.align_ylabels([ax, ax_hist])

    # Section 4.4: the sidecar records which probability series the plotted bins
    # are, and the note is worded from that record.  A call-site note that is
    # used for a raw figure is prefixed so the note and the sidecar agree; the
    # calibrated model's intercept/slope are not presented as the drawing when
    # the plotted series is raw.
    if note is not None and scale == "raw" and "raw" not in note.lower():
        note = "Raw (uncalibrated) predicted probabilities. " + note
    calibration_encoding: dict[str, Any] = {"prediction_scale": scale}
    if calibration_intercept is not None:
        calibration_encoding["intercept"] = _opt_float(calibration_intercept, "calibration_intercept")
    if calibration_slope is not None:
        calibration_encoding["slope"] = _opt_float(calibration_slope, "calibration_slope")
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="calibration",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values=clean_bins,
        tick_labels=[f"Bin {index + 1}" for index in range(len(clean_bins))],
        encodings={
            "observed": {"shape": "circle", "color": OKABE_ITO["blue"]},
            "interval": (
                "vertical 95% confidence interval"
                if intervals_drawn
                else "not drawn (the analysis recorded no confidence interval)"
            ),
            "reference": "diagonal dotted line (perfect calibration)",
            "smoothed": "vermillion solid line" if smoothed_drawn else "not drawn (fewer than 3 bins)",
            "lower_panel": "histogram of predicted probabilities",
            "prediction_scale": scale,
            "calibration": calibration_encoding,
        },
        binning={"scheme": "equal_frequency", "n_bins": len(clean_bins)},
        caption_title=title,
        caption_note=note,
        extra={
            "prediction_scale": scale,
            "populated_bins": len(populated),
            "bins_with_interval": len(interval_rows),
            "calibration_intercept": _opt_float(calibration_intercept, "calibration_intercept"),
            "calibration_slope": _opt_float(calibration_slope, "calibration_slope"),
            "x_limits": [axes_min, axes_max],
            "y_limits": [y_limit_low, y_limit_high],
        },
    )
    return sidecar


# ---------------------------------------------------------------------------
# 5. ROC and precision-recall
# ---------------------------------------------------------------------------


def roc_pr_plot(
    curves: Sequence[Mapping[str, Any]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    base_rate: Any,
    outcome_label: str = "outcome",
    primary_model: Optional[str] = None,
    # Phase 1i round 1: the paired battery has five models including the
    # selected StackingEnsemble; the old four-model cap raised ("at most 4
    # models (got 5)") and the retry dropped the selected model, so the figure
    # left out the model the paper selects.  Five is the legend cap.
    max_models: int = 5,
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: float = 4.0,
) -> dict[str, Any]:
    """ROC and precision-recall curves in two panels, at most four models (H17).

    curves: list of {name, fpr, tpr, auc, [auc_ci_lower, auc_ci_upper], recall,
    precision, [pr_auc, pr_auc_ci_lower, pr_auc_ci_upper]}. The model the text
    calls primary/best must always be in the figure (primary_model): if it is
    missing the helper refuses rather than plotting a battery the text does not
    discuss. The legend reads "AUC = .79 [.76, .82]" -- leading zero by type,
    APA style for a discrimination statistic bounded by 1. The base-rate line
    is labelled in its own legend, not across the curves.
    """
    apply_style()
    if not isinstance(curves, (list, tuple)) or not curves:
        raise PlotContractError("roc_pr_plot needs at least one model's curves")
    if max_models <= 0:
        raise PlotContractError("max_models must be positive")
    base_rate_value = _as_float(base_rate, "base_rate")
    normalised: list[dict[str, Any]] = []
    for raw in curves:
        if not isinstance(raw, Mapping):
            raise PlotContractError(f"curve {raw!r} is not a mapping")
        name_source = str(_row_get(raw, ("name", "model", "label")))
        name = _clean_model(name_source)[0]
        fpr = np.asarray(list(_row_get(raw, ("fpr", "false_positive_rate"))), dtype=float)
        tpr = np.asarray(list(_row_get(raw, ("tpr", "true_positive_rate", "sensitivity"))), dtype=float)
        recall = np.asarray(list(_row_get(raw, ("recall", "pr_recall", "recalls"))), dtype=float)
        precision = np.asarray(list(_row_get(raw, ("precision", "precisions"))), dtype=float)
        for array_name, array in (("fpr", fpr), ("tpr", tpr), ("recall", recall), ("precision", precision)):
            if array.size < 2:
                raise PlotContractError(f"model {name!r} has fewer than two {array_name} points")
            if not np.all(np.isfinite(array)):
                raise PlotContractError(f"model {name!r} has non-finite {array_name} points")
        auc = _as_float(_row_get(raw, ("auc", "auroc")), f"{name} AUC")
        encoding = model_encoding(name_source)
        normalised.append(
            {
                "name": name,
                "display_name": encoding["display_name"],
                "encoding": encoding,
                "fpr": fpr,
                "tpr": tpr,
                "recall": recall,
                "precision": precision,
                "auc": auc,
                "auc_ci_lower": _opt_float(_row_get(raw, ("auc_ci_lower", "auc_lower"), required=False), f"{name} AUC lower"),
                "auc_ci_upper": _opt_float(_row_get(raw, ("auc_ci_upper", "auc_upper"), required=False), f"{name} AUC upper"),
                "pr_auc": _opt_float(_row_get(raw, ("pr_auc", "average_precision"), required=False), f"{name} PR-AUC"),
                "pr_auc_ci_lower": _opt_float(_row_get(raw, ("pr_auc_ci_lower",), required=False), f"{name} PR-AUC lower"),
                "pr_auc_ci_upper": _opt_float(_row_get(raw, ("pr_auc_ci_upper",), required=False), f"{name} PR-AUC upper"),
            }
        )
    display_names = [entry["display_name"] for entry in normalised]
    if len(set(display_names)) != len(display_names):
        raise PlotContractError("two curves resolve to the same display model name")
    if len(normalised) > max_models:
        # Keep the selected model and the strongest others; never drop the
        # model the paper selects just because the battery is large.
        by_auc = sorted(normalised, key=lambda item: item["auc"], reverse=True)
        selected: list[dict[str, Any]] = by_auc[:max_models]
        if primary_model:
            wanted_primary = display_model_name(str(primary_model)).lower()
            hit = [
                item
                for item in normalised
                if item["display_name"].lower() == wanted_primary
                or item["name"].lower() == str(primary_model).lower()
            ]
            if hit and hit[0] not in selected:
                selected = [hit[0]] + by_auc[: max_models - 1]
        # Preserve the caller's series order without the builtin id(): this
        # function's parameter is named id (the display id).
        selected_set = list(selected)
        normalised = [
            item for item in normalised if any(item is kept for kept in selected_set)
        ]
    primary_hit = None
    if primary_model:
        wanted = str(primary_model)
        for entry in normalised:
            if entry["display_name"].lower() == display_model_name(wanted).lower() or entry["name"].lower() == wanted.lower():
                primary_hit = entry
                break
        if primary_hit is None:
            raise PlotContractError(
                "the model the text calls primary/best ("
                + repr(wanted)
                + ") is not in the plotted curves; the figure must include it"
            )
    elif normalised:
        # The first curve is the primary model when the caller names none.
        primary_hit = normalised[0]

    def _legend_label(entry: Mapping[str, Any]) -> str:
        # Section 4.3: the legend names the series it draws and prints no metric.
        # The performance table is the display that owns the AUC; a figure legend
        # that computed its own AUC printed .77 for the model Table 2 printed as
        # .780 (the r2 paired Figure 1).  One quantity, one display, one source.
        return entry["display_name"]

    width, height = _figsize(width, float(height))
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(width, height), sharey=False)
    from matplotlib.lines import Line2D

    for entry in normalised:
        encoding = entry["encoding"]
        kwargs = {
            "color": encoding["color"],
            "linestyle": encoding["linestyle"],
            "linewidth": 1.0,
            "rasterized": True,
        }
        ax_roc.plot(entry["fpr"], entry["tpr"], label=_legend_label(entry), **kwargs)
        ax_pr.plot(entry["recall"], entry["precision"], **kwargs)
    ax_roc.plot([0, 1], [0, 1], color=OKABE_ITO["grey"], linestyle=":", linewidth=1.0)
    ax_roc.set_xlabel("False positive rate", fontsize=FONT_BASE)
    ax_roc.set_ylabel("True positive rate", fontsize=FONT_BASE)
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1)
    _style_axis(ax_roc)

    ax_pr.axhline(
        base_rate_value,
        color=OKABE_ITO["vermillion"],
        linestyle="--",
        linewidth=MIN_LINE_PT,
    )
    ax_pr.set_xlabel("Recall (sensitivity)", fontsize=FONT_BASE)
    ax_pr.set_ylabel("Precision (positive predictive value)", fontsize=FONT_BASE)
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1)
    _style_axis(ax_pr)

    handles, labels = ax_roc.get_legend_handles_labels()
    _legend(ax_roc, n_entries=len(handles), handles=handles, labels=labels)
    _legend(
        ax_pr,
        n_entries=1,
        handles=[
            Line2D([], [], color=OKABE_ITO["vermillion"], linestyle="--", linewidth=MIN_LINE_PT,
                   label="Base rate (" + bounded_number(base_rate_value) + ")")
        ],
        labels=["Base rate (" + bounded_number(base_rate_value) + ")"],
    )
    fig.tight_layout()
    hint = {
        "panels": [
            {
                "index": 1,
                "title": "Receiver operating characteristic",
                "description": "receiver operating characteristic curves",
            },
            {
                "index": 2,
                "title": "Precision-recall",
                "description": "precision-recall curves",
            },
        ],
        "series": [{"name": entry["display_name"]} for entry in normalised],
        "reference_lines": [
            {"role": "chance", "style": "dotted", "value": None},
            {"role": "base rate", "style": "dashed", "value": base_rate_value},
        ],
        "interval_marks": {"drawn": False, "level": None, "orientation": None, "width_pt": None},
        "before_after": False,
    }
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="roc_pr",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values={
            "base_rate": base_rate_value,
            "primary_model": primary_hit["display_name"] if primary_hit else None,
            "models": {
                entry["display_name"]: {
                    "auc": entry["auc"],
                    "auc_ci_lower": entry["auc_ci_lower"],
                    "auc_ci_upper": entry["auc_ci_upper"],
                    "pr_auc": entry["pr_auc"],
                    "pr_auc_ci_lower": entry["pr_auc_ci_lower"],
                    "pr_auc_ci_upper": entry["pr_auc_ci_upper"],
                }
                for entry in normalised
            },
            "curves": {
                entry["display_name"]: {
                    "roc": dict(zip(("fpr", "tpr"), _downsample(entry["fpr"], entry["tpr"]))),
                    "pr": dict(zip(("recall", "precision"), _downsample(entry["recall"], entry["precision"]))),
                }
                for entry in normalised
            },
        },
        tick_labels=[entry["display_name"] for entry in normalised],
        encodings={
            "models": {
                entry["display_name"]: {
                    "color": entry["encoding"]["color"],
                    "linestyle": entry["encoding"]["linestyle"],
                    "marker": entry["encoding"]["marker"],
                }
                for entry in normalised
            },
            "chance_line": "dotted diagonal",
            "base_rate_line": {"value": base_rate_value, "style": "dashed"},
        },
        binning=None,
        caption_title=title,
        caption_note=note,
        encodings_hint=hint,
        extra={
            "models": [entry["display_name"] for entry in normalised],
            "primary_model": primary_hit["display_name"] if primary_hit else None,
            "base_rate": base_rate_value,
            "outcome_label": _clean_text(outcome_label, "outcome_label"),
        },
    )
    return sidecar

# 6. Feature attribution
# ---------------------------------------------------------------------------


def attribution_plot(
    features: Sequence[Mapping[str, Any]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    unit_label: str = "log-odds",
    max_features: int = 15,
    partition_n: Optional[int] = None,
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: Optional[float] = None,
) -> dict[str, Any]:
    """Mean absolute SHAP value per feature, in log-odds units.

    features: {feature, shap_mean_abs, [ci_lower, ci_upper]}. The bar chart is
    the main-text attribution display; the beeswarm is an appendix display and
    is deliberately not produced here.

    n is the number of rows the attribution was computed on; partition_n is the
    size of the plotted partition when those rows are a subsample of it (the r2
    paired/ho_pred cells computed SHAP on 1,000 sampled test rows).  The note
    states the subsample and the partition size; it never labels the subsample
    as the partition's n (section 4.3).
    """
    apply_style()
    if not isinstance(features, (list, tuple)) or not features:
        raise PlotContractError("attribution_plot needs a non-empty list of features")
    max_features = int(max_features)
    if max_features <= 0:
        raise PlotContractError("max_features must be positive")
    shap_sample_n = _as_count(n, "n")
    partition_size: Optional[int] = None
    if partition_n is not None:
        partition_size = _as_count(partition_n, "partition_n")
        if partition_size < shap_sample_n:
            raise PlotContractError(
                "attribution_plot: partition_n (" + str(partition_size)
                + ") is smaller than the attribution sample n (" + str(shap_sample_n) + ")"
            )
    cleaned: list[dict[str, Any]] = []
    for raw in features:
        if not isinstance(raw, Mapping):
            raise PlotContractError(f"feature {raw!r} is not a mapping")
        label = _reader_variable_label(
            _clean_text(_row_get(raw, ("feature", "feature_label", "label")), "feature label")
        )
        value = _as_float(_row_get(raw, ("shap_mean_abs", "mean_abs_shap", "importance")), f"{label} mean |SHAP|")
        cleaned.append(
            {
                "feature": label,
                "shap_mean_abs": value,
                "ci_lower": _opt_float(_row_get(raw, ("ci_lower", "lower"), required=False), f"{label} lower"),
                "ci_upper": _opt_float(_row_get(raw, ("ci_upper", "upper"), required=False), f"{label} upper"),
            }
        )
    cleaned.sort(key=lambda item: item["shap_mean_abs"], reverse=True)
    cleaned = cleaned[:max_features]
    height = float(height) if height is not None else min(MAX_HEIGHT - 0.2, max(2.8, 1.0 + 0.32 * len(cleaned)))
    width, height = _figsize(width, height)
    fig, ax = plt.subplots(figsize=(width, height))
    positions = list(reversed(range(len(cleaned))))
    values = [item["shap_mean_abs"] for item in cleaned]
    ax.barh(
        positions,
        values,
        height=0.62,
        color=OKABE_ITO["blue"],
        edgecolor=OKABE_ITO["black"],
        linewidth=MIN_LINE_PT,
        rasterized=True,
    )
    for position, item in zip(positions, cleaned):
        if item["ci_lower"] is not None and item["ci_upper"] is not None:
            ax.plot(
                [item["ci_lower"], item["ci_upper"]],
                [position, position],
                color=OKABE_ITO["black"],
                linewidth=MIN_LINE_PT,
            )
    ax.set_yticks(positions)
    ax.set_yticklabels([item["feature"] for item in cleaned], fontsize=FONT_TICK)
    ax.set_xlabel(f"Mean absolute SHAP value ({_clean_text(unit_label, 'unit_label')})", fontsize=FONT_BASE)
    ax.set_ylim(-0.7, len(cleaned) - 0.3)
    _style_axis(ax)
    fig.tight_layout()
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="attribution",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values=cleaned,
        tick_labels=[item["feature"] for item in cleaned],
        encodings={
            "bar": {"color": OKABE_ITO["blue"], "meaning": "mean absolute SHAP value"},
            "units": _clean_text(unit_label, "unit_label"),
            "shap_sample_n": shap_sample_n,
            "partition_n": partition_size,
        },
        binning=None,
        caption_title=title,
        caption_note=note,
        extra={
            "unit_label": _clean_text(unit_label, "unit_label"),
            "shap_sample_n": shap_sample_n,
            "partition_n": partition_size,
        },
    )
    return sidecar


# ---------------------------------------------------------------------------
# 7. Partial dependence (one small-multiples figure)
# ---------------------------------------------------------------------------


def partial_dependence_plot(
    panels: Sequence[Mapping[str, Any]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    y_label: str,
    ncols: int = 3,
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: Optional[float] = None,
) -> dict[str, Any]:
    """Partial dependence for several features in one small-multiples figure.

    panels: {feature, x, y, [rug], [x_label]}. Never one figure per feature
    (the 1d dropout paper shipped three figures with the same caption). The
    y-axis is shared and labelled with the predicted quantity; each panel title
    is the feature's registry label; a rug shows the observed distribution.
    """
    apply_style()
    if not isinstance(panels, (list, tuple)) or not panels:
        raise PlotContractError("partial_dependence_plot needs a non-empty list of panels")
    cleaned: list[dict[str, Any]] = []
    for raw in panels:
        if not isinstance(raw, Mapping):
            raise PlotContractError(f"panel {raw!r} is not a mapping")
        feature = _clean_text(_row_get(raw, ("feature", "feature_label", "label")), "panel feature label")
        x = np.asarray(list(_row_get(raw, ("x", "grid", "values"))), dtype=float)
        y = np.asarray(list(_row_get(raw, ("y", "predicted", "pdp"))), dtype=float)
        if x.size < 2 or y.size != x.size:
            raise PlotContractError(f"panel {feature!r} needs >=2 matching x/y points")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise PlotContractError(f"panel {feature!r} has non-finite points")
        rug_raw = _row_get(raw, ("rug", "observed", "data"), required=False)
        rug = np.asarray(list(rug_raw), dtype=float) if rug_raw is not None else None
        if rug is not None and rug.size and not np.all(np.isfinite(rug)):
            raise PlotContractError(f"panel {feature!r} rug has non-finite values")
        cleaned.append(
            {
                "feature": feature,
                "x": x,
                "y": y,
                "rug": rug,
                "x_label": _clean_text(
                    _row_get(raw, ("x_label", "unit_label"), required=False) or "Feature value",
                    f"{feature} x_label",
                ),
            }
        )
    ncols = int(ncols)
    if ncols <= 0:
        raise PlotContractError("ncols must be positive")
    nrows = int(math.ceil(len(cleaned) / float(ncols)))
    height = float(height) if height is not None else min(MAX_HEIGHT - 0.2, max(2.7, 1.15 + 1.55 * nrows))
    width, height = _figsize(width, height)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(width, height),
        sharey=True,
        squeeze=False,
    )
    flat = [axis for row in axes for axis in row]
    for axis, panel in zip(flat, cleaned):
        axis.plot(
            panel["x"],
            panel["y"],
            color=OKABE_ITO["blue"],
            linewidth=1.0,
            rasterized=True,
        )
        if panel["rug"] is not None and panel["rug"].size:
            rug_y = float(panel["y"].min())
            span = max(1e-9, float(panel["y"].max()) - rug_y)
            axis.plot(
                panel["rug"],
                np.full(panel["rug"].shape, rug_y - 0.03 * span),
                marker="|",
                linestyle="None",
                markersize=4.0,
                color=OKABE_ITO["black"],
                rasterized=True,
            )
        axis.set_title(panel["feature"], fontsize=FONT_BASE, pad=4.0)
        axis.set_xlabel(panel["x_label"], fontsize=FONT_TICK)
        _style_axis(axis)
    for axis in flat[len(cleaned):]:
        axis.set_visible(False)
    fig.supylabel(_clean_text(y_label, "y_label"), fontsize=FONT_BASE)
    fig.tight_layout()
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="partial_dependence",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values={
            "panels": {
                panel["feature"]: {
                    "x": _downsample(panel["x"], panel["y"])[0],
                    "y": _downsample(panel["x"], panel["y"])[1],
                    "n_rug": int(panel["rug"].size) if panel["rug"] is not None else 0,
                    "x_label": panel["x_label"],
                }
                for panel in cleaned
            }
        },
        tick_labels=[panel["feature"] for panel in cleaned],
        encodings={
            "line": {"color": OKABE_ITO["blue"], "meaning": "partial dependence"},
            "rug": "observed values along the baseline",
            "shared_y_axis": _clean_text(y_label, "y_label"),
        },
        binning=None,
        caption_title=title,
        caption_note=note,
        extra={"y_label": _clean_text(y_label, "y_label")},
    )
    return sidecar


# ---------------------------------------------------------------------------
# 8. Psychometric information / conditional SE curves
# ---------------------------------------------------------------------------


def psychometric_info_plot(
    curves: Sequence[Mapping[str, Any]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    mode: Optional[str] = None,
    x_label: str = "Latent trait (theta)",
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: float = 4.2,
) -> dict[str, Any]:
    """Test information or conditional standard-error curves.

    curves: {label, theta, information} or {label, theta, se}; mode is inferred
    when omitted. One line per scale/group; at most five, which is the legend
    limit.

    mode="information_and_se" (Phase 1j WP5) draws ONE information curve and,
    on a second y-axis, the conditional standard error of measurement it
    implies, SE(theta) = 1 / sqrt(I(theta)); the sidecar records both series.
    """
    apply_style()
    if not isinstance(curves, (list, tuple)) or not curves:
        raise PlotContractError("psychometric_info_plot needs at least one curve")
    if len(curves) > 5:
        raise PlotContractError("psychometric_info_plot draws at most five curves (APA legend limit)")
    combined = mode == "information_and_se"
    if combined and len(curves) != 1:
        raise PlotContractError("mode='information_and_se' draws one information curve and its standard error")
    resolved_mode = None if combined else mode
    cleaned: list[dict[str, Any]] = []
    for raw in curves:
        if not isinstance(raw, Mapping):
            raise PlotContractError(f"curve {raw!r} is not a mapping")
        label = _clean_text(_row_get(raw, ("label", "name", "scale")), "curve label")
        theta = np.asarray(list(_row_get(raw, ("theta", "trait", "x"))), dtype=float)
        info_raw = _row_get(raw, ("information", "info"), required=False)
        se_raw = _row_get(raw, ("se", "conditional_se", "standard_error"), required=False)
        if info_raw is not None:
            values = np.asarray(list(info_raw), dtype=float)
            curve_mode = "information"
        elif se_raw is not None:
            values = np.asarray(list(se_raw), dtype=float)
            curve_mode = "se"
        else:
            raise PlotContractError(f"curve {label!r} has neither information nor se values")
        if resolved_mode is None:
            resolved_mode = curve_mode
        elif resolved_mode != curve_mode:
            raise PlotContractError("all psychometric curves must share the same mode")
        if theta.size < 2 or values.size != theta.size:
            raise PlotContractError(f"curve {label!r} needs >=2 matching theta/value points")
        if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(values))):
            raise PlotContractError(f"curve {label!r} has non-finite points")
        cleaned.append({"label": label, "theta": theta, "values": values})
    se_curve: dict[str, Any] | None = None
    if combined:
        if resolved_mode != "information":
            raise PlotContractError("mode='information_and_se' needs an information curve")
        if not np.all(cleaned[0]["values"] > 0):
            raise PlotContractError("the standard error needs positive information at every theta")
        se_curve = {
            "label": "Conditional standard error",
            "theta": cleaned[0]["theta"],
            "values": 1.0 / np.sqrt(cleaned[0]["values"]),
        }
        resolved_mode = "information_and_se"
    if resolved_mode not in ("information", "se", "information_and_se"):
        resolved_mode = "information"

    width, height = _figsize(width, float(height))
    fig, ax = plt.subplots(figsize=(width, height))
    for index, curve in enumerate(cleaned):
        color = OKABE_ITO[PALETTE_ORDER[index % len(PALETTE_ORDER)]]
        linestyle = LINESTYLES[index % len(LINESTYLES)]
        ax.plot(curve["theta"], curve["values"], color=color, linestyle=linestyle, linewidth=1.0, label=curve["label"])
    ax.set_xlabel(_clean_text(x_label, "x_label"), fontsize=FONT_BASE)
    ax.set_ylabel(
        "Conditional standard error of measurement" if resolved_mode == "se" else "Test information",
        fontsize=FONT_BASE,
    )
    _style_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    if se_curve is not None:
        se_axis = ax.twinx()
        se_axis.plot(
            se_curve["theta"], se_curve["values"], color=OKABE_ITO[PALETTE_ORDER[1 % len(PALETTE_ORDER)]],
            linestyle=LINESTYLES[1 % len(LINESTYLES)], linewidth=1.0, label=se_curve["label"],
        )
        se_axis.set_ylabel("Conditional standard error of measurement", fontsize=FONT_BASE)
        for side in ("top", "left", "bottom"):
            se_axis.spines[side].set_visible(False)
        se_axis.spines["right"].set_linewidth(MIN_LINE_PT)
        se_axis.tick_params(axis="y", which="major", width=MIN_LINE_PT, length=3.0, labelsize=FONT_TICK)
        extra_handles, extra_labels = se_axis.get_legend_handles_labels()
        handles, labels = handles + extra_handles, labels + extra_labels
    if handles:
        _legend(ax, n_entries=len(handles), handles=handles, labels=labels, loc="best")
    fig.tight_layout()
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="psychometric_info",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values={
            "mode": resolved_mode,
            "curves": {
                curve["label"]: dict(zip(("theta", "values"), _downsample(curve["theta"], curve["values"])))
                for curve in cleaned
            },
            **({"se_curves": {se_curve["label"]: dict(zip(("theta", "values"),
                                                          _downsample(se_curve["theta"], se_curve["values"])))}}
               if se_curve is not None else {}),
        },
        tick_labels=[curve["label"] for curve in cleaned] + ([se_curve["label"]] if se_curve is not None else []),
        encodings={
            "curves": {
                curve["label"]: {
                    "color": OKABE_ITO[PALETTE_ORDER[index % len(PALETTE_ORDER)]],
                    "linestyle": LINESTYLES[index % len(LINESTYLES)],
                }
                for index, curve in enumerate(cleaned)
            },
            "axis": {
                "information": "test information",
                "se": "conditional standard error",
                "information_and_se": "test information, with the conditional standard error on a second y-axis",
            }[resolved_mode],
            "mode": resolved_mode,
        },
        binning=None,
        caption_title=title,
        caption_note=note,
        extra={"mode": resolved_mode},
    )
    return sidecar


# ---------------------------------------------------------------------------
# 9. Loadings dot plot
# ---------------------------------------------------------------------------


def loadings_dotplot(
    items: Sequence[Mapping[str, Any]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    x_label: str = "Standardized loading",
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: Optional[float] = None,
) -> dict[str, Any]:
    """Standardized loadings with confidence intervals, one row per item.

    items: {item, loading, [ci_lower, ci_upper]}. Item labels are the short
    registry labels, never item codes.
    """
    apply_style()
    if not isinstance(items, (list, tuple)) or not items:
        raise PlotContractError("loadings_dotplot needs a non-empty list of items")
    cleaned: list[dict[str, Any]] = []
    for raw in items:
        if not isinstance(raw, Mapping):
            raise PlotContractError(f"loading row {raw!r} is not a mapping")
        label = _clean_text(_row_get(raw, ("item", "item_label", "label", "indicator")), "item label")
        loading = _as_float(_row_get(raw, ("loading", "standardized_loading", "estimate")), f"{label} loading")
        cleaned.append(
            {
                "item": label,
                "loading": loading,
                "ci_lower": _opt_float(_row_get(raw, ("ci_lower", "lower"), required=False), f"{label} lower"),
                "ci_upper": _opt_float(_row_get(raw, ("ci_upper", "upper"), required=False), f"{label} upper"),
            }
        )
    xs = [item["loading"] for item in cleaned]
    half_widths: list[float] = []
    for item in cleaned:
        if item["ci_lower"] is not None:
            xs.append(item["ci_lower"])
        if item["ci_upper"] is not None:
            xs.append(item["ci_upper"])
        if item["ci_lower"] is not None and item["ci_upper"] is not None:
            half_widths.append(0.5 * abs(item["ci_upper"] - item["ci_lower"]))
    note_mentions_zero = bool(
        note and re.search(r"dashed|zero\s+line", str(note), re.IGNORECASE)
    )
    tight_positive_zoom = bool(
        xs
        and min(xs) >= 0.30
        and half_widths
        and max(half_widths) < 0.025
        and not note_mentions_zero
    )
    marker_size = 3.8 if tight_positive_zoom else 5.0

    raw_labels = [str(item["item"]) for item in cleaned]
    display_labels = [
        textwrap.fill(lbl, width=42, break_long_words=False, break_on_hyphens=False)
        if len(lbl) > 44
        else lbl
        for lbl in raw_labels
    ]
    max_wrapped_lines = max((lbl.count("\n") + 1 for lbl in display_labels), default=1)
    if max_wrapped_lines >= 3:
        row_h, base_min_h = 0.42, 3.6
    elif max_wrapped_lines == 2:
        row_h, base_min_h = 0.38, 3.4
    else:
        row_h, base_min_h = 0.30, 2.6
    height = (
        float(height)
        if height is not None
        else min(MAX_HEIGHT - 0.2, max(base_min_h, 1.1 + row_h * len(cleaned)))
    )
    width, height = _figsize(width, height)
    fig, ax = plt.subplots(figsize=(width, height))
    positions = list(reversed(range(len(cleaned))))
    for position, item in zip(positions, cleaned):
        if item["ci_lower"] is not None and item["ci_upper"] is not None:
            ax.plot(
                [item["ci_lower"], item["ci_upper"]],
                [position, position],
                color=OKABE_ITO["black"],
                linewidth=MIN_LINE_PT,
            )
        ax.plot(
            [item["loading"]],
            [position],
            marker="o",
            markersize=marker_size,
            markerfacecolor=OKABE_ITO["bluish_green"],
            markeredgecolor=OKABE_ITO["black"],
            markeredgewidth=MIN_LINE_PT,
            linestyle="None",
        )
    if tight_positive_zoom:
        span = max(max(xs) - min(xs), 0.10)
        pad = max(0.025, 0.12 * span)
        ax.set_xlim(max(0.05, min(xs) - pad), max(xs) + pad)
        encodings_dict: dict[str, Any] = {
            "point": {"shape": "circle", "color": OKABE_ITO["bluish_green"]},
            "interval": "horizontal 95% confidence interval",
        }
    else:
        ax.axvline(0.0, color=OKABE_ITO["grey"], linestyle="--", linewidth=MIN_LINE_PT)
        encodings_dict = {
            "point": {"shape": "circle", "color": OKABE_ITO["bluish_green"]},
            "interval": "horizontal 95% confidence interval",
            "reference": "dashed zero line",
        }
    ax.set_yticks(positions)
    ax.set_yticklabels(display_labels, fontsize=FONT_TICK)
    ax.set_ylim(-0.7, len(cleaned) - 0.3)
    ax.set_xlabel(_clean_text(x_label, "x_label"), fontsize=FONT_BASE)
    _style_axis(ax)
    fig.tight_layout()
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="loadings",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values=cleaned,
        tick_labels=[item["item"] for item in cleaned],
        encodings=encodings_dict,
        binning=None,
        caption_title=title,
        caption_note=note,
    )
    return sidecar


# ---------------------------------------------------------------------------
# 10. DIF dot plot
# ---------------------------------------------------------------------------

#: Default DIF flagging bands.  Phase 1g section 4.4 (I17): the drawn
#: thresholds are the certified McFadden rule's, not an unstated symmetric
#: band that contradicts the paper's stated rule.  One registry key
#: (DIF_DECISION_RULE) feeds the helper, the figure-contract fallback and the
#: release check, so the drawing and the stated rule cannot drift apart.
DEFAULT_DIF_BANDS: tuple[dict[str, Any], ...] = tuple(
    dict(band) for band in DIF_DECISION_RULE["bands"]
)


def _recorded_facet_n(block: Mapping[str, Any]) -> Optional[int]:
    """The n of the analysis a recorded DIF facet actually plotted.

    The recorded P5_dif block stores the listwise-available n and, when the
    analysis restricted the sample (SES quintile extremes), the group sizes
    including a "nan" residual: the analysed n is the sum of the named groups.
    Phase 1i round 1: psy_hsls's SES facet recorded n = 18,472 for the listwise
    sample but analysed 5,021 + 2,673 = 7,694 students.
    """
    groups = block.get("groups") if isinstance(block, Mapping) else None
    if isinstance(groups, Mapping) and groups:
        missing_keys = {"nan", "na", "missing", "none", ""}
        named: list[int] = []
        for key, value in groups.items():
            if str(key).strip().lower() in missing_keys:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if int(value) > 0:
                named.append(int(value))
        if named:
            return sum(named)
    raw = block.get("n") if isinstance(block, Mapping) else None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw <= 0:
        return None
    return int(raw)


def dif_dotplot(
    items: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    x_label: str = "DIF effect size (McFadden ΔR²)",
    bands: Sequence[Mapping[str, Any]] = DEFAULT_DIF_BANDS,
    group_labels: Optional[Mapping[str, str]] = None,
    item_labels: Optional[Mapping[str, str]] = None,
    facet_ns: Optional[Mapping[str, Any]] = None,
    dif_record: Optional[Mapping[str, Any]] = None,
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: Optional[float] = None,
) -> dict[str, Any]:
    """DIF effect sizes, one facet per grouping variable (H18).

    items: either a flat list of {item, effect, [ci_lower, ci_upper],
    [flagged], [group]} rows, or a mapping grouping variable -> rows. One
    facet per grouping variable, labelled from the registry (group_labels);
    item labels come from the registry's short item text (item_labels). For a
    non-negative effect size (McFadden delta R2 cannot be negative) the x-axis
    starts at 0. The flagging thresholds are drawn as labelled lines, and the
    intervals are drawn where recorded; the note mentions intervals only then.

    dif_record is the recorded results.measurement_results.P5_dif block. When it
    is given, the per-facet n recorded by the analysis is what the figure
    records and the note prints (never the analytic-sample n or a caller's
    facet_ns); the sidecar n is one of the recorded per-facet ns so the page
    check's one-n-for-several-facets conflict cannot fire on a correct figure.
    """
    apply_style()
    facets: dict[str, list[Mapping[str, Any]]] = {}
    if isinstance(items, Mapping):
        for group, rows in items.items():
            facets[str(group)] = list(rows or [])
    elif isinstance(items, (list, tuple)):
        for raw in items:
            if not isinstance(raw, Mapping):
                raise PlotContractError(f"DIF row {raw!r} is not a mapping")
            group = str(raw.get("group") or raw.get("grouping") or "All students")
            facets.setdefault(group, []).append(raw)
    else:
        raise PlotContractError("dif_dotplot needs a list of rows or a mapping of facets")
    if not facets or not any(rows for rows in facets.values()):
        raise PlotContractError("dif_dotplot needs a non-empty list of items")
    clean_bands: list[dict[str, Any]] = []
    for band in bands or ():
        if not isinstance(band, Mapping):
            raise PlotContractError(f"band {band!r} is not a mapping")
        try:
            lower = _as_float(band.get("lower"), "band lower")
            upper = _as_float(band.get("upper"), "band upper")
        except AttributeError:
            raise PlotContractError(f"band {band!r} is not a mapping") from None
        clean_bands.append(
            {
                "label": _clean_text(band.get("label") or "threshold", "band label"),
                "lower": lower,
                "upper": upper,
            }
        )
    # Section 4.4: the drawn thresholds and the stated rule are one key.  A
    # caller may reshape the bands, but the flagging/large thresholds it draws
    # must be the certified rule's (.02/.05); the 1f figure drew an unstated
    # .10/.20 while the paper stated .02/.05 (I17).
    rule_thresholds = [
        round(float(value), 9) for value in DIF_DECISION_RULE["thresholds"]
    ]
    band_edges = {
        round(float(edge), 9)
        for band in clean_bands
        for edge in (band["lower"], band["upper"])
    }
    missing_rule_edges = [
        value for value in rule_thresholds if value not in band_edges
    ]
    if missing_rule_edges:
        raise PlotContractError(
            "DIF bands must be drawn from DIF_DECISION_RULE: the certified "
            "flagging threshold .02 and the large-effect threshold .05 are not "
            "among the drawn band edges " + repr(sorted(band_edges))
        )
    cleaned_facets: dict[str, list[dict[str, Any]]] = {}
    all_effects: list[float] = []
    for group, rows in facets.items():
        label = str((group_labels or {}).get(group, group))
        cleaned: list[dict[str, Any]] = []
        for index, raw in enumerate(rows):
            item = raw.get("item") or raw.get("item_label") or raw.get("label") or raw.get("indicator")
            item_text = str((item_labels or {}).get(str(item), item) or f"Item {index + 1}")
            effect = _as_float(raw.get("effect", raw.get("effect_size", raw.get("estimate", raw.get("delta")))), f"{item_text} effect")
            lower = _opt_float(raw.get("ci_lower", raw.get("lower")), f"{item_text} lower")
            upper = _opt_float(raw.get("ci_upper", raw.get("upper")), f"{item_text} upper")
            if lower is not None and upper is not None and lower > upper:
                raise PlotContractError(f"row {item_text!r} has ci_lower > ci_upper")
            flagged = raw.get("flagged", raw.get("flag"))
            cleaned.append(
                {
                    "item": _clean_text(item_text, "item label"),
                    "effect": effect,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "flagged": bool(flagged) if flagged is not None else None,
                }
            )
            all_effects.append(effect)
        cleaned_facets[label] = cleaned
    facet_ns_clean: dict[str, int] = {}
    if isinstance(dif_record, Mapping):
        # Phase 1i round 1: the recorded per-facet analysis n decides the
        # plotted/noted n; a caller-supplied facet_ns or the analytic n is
        # never used when the record is present.  A restricted analysis (the
        # SES-quintile-extremes facet) records the restriction in its groups
        # dict; the analysed n is the sum of the named groups, not the
        # listwise-available total.
        for raw_group, block in dif_record.items():
            if not isinstance(block, Mapping):
                continue
            label = str((group_labels or {}).get(str(raw_group), raw_group))
            count = _recorded_facet_n(block)
            if count is not None:
                facet_ns_clean[label] = count
    if not facet_ns_clean:
        for key, value in (facet_ns or {}).items():
            try:
                count = int(value)
            except (TypeError, ValueError):
                continue
            facet_ns_clean[str((group_labels or {}).get(key, key))] = count
    # The recorded n of the plotted partitions, never the analytic n.
    plot_n = n
    if facet_ns_clean and int(_as_count(n, "n")) not in set(facet_ns_clean.values()):
        plot_n = max(facet_ns_clean.values())
    heights = [max(1.4, 0.42 * len(rows) + 1.05) for rows in cleaned_facets.values()]
    total_height = float(height) if height is not None else min(MAX_HEIGHT - 0.2, sum(heights) + 0.4)
    width, height = _figsize(width, total_height)
    fig, axes = plt.subplots(
        len(cleaned_facets), 1, figsize=(width, height), squeeze=False,
        gridspec_kw={"height_ratios": heights},
    )
    flat_axes = [row[0] for row in axes]
    interval_drawn = any(
        row["ci_lower"] is not None and row["ci_upper"] is not None
        for rows in cleaned_facets.values()
        for row in rows
    )
    non_negative = all(effect >= 0 for effect in all_effects) if all_effects else False
    x_high = max(all_effects) if all_effects else 1.0
    if interval_drawn:
        x_high = max(
            [x_high]
            + [
                row["ci_upper"]
                for rows in cleaned_facets.values()
                for row in rows
                if row["ci_upper"] is not None
            ]
        )
    for band in clean_bands:
        if band["upper"] > 0:
            x_high = max(x_high, band["upper"])
    x_low = 0.0 if non_negative else min([0.0] + all_effects)
    pad = 0.08 * (x_high - x_low if x_high > x_low else 1.0)
    x_high += pad
    if non_negative:
        x_low = 0.0
    else:
        x_low -= pad
    visible_bands = [
        band for band in clean_bands if band["upper"] > x_low and band["lower"] < x_high
    ]
    panel_rows: list[dict[str, Any]] = []
    for axis, (group_label, rows) in zip(flat_axes, cleaned_facets.items()):
        positions = list(reversed(range(len(rows))))
        for band in clean_bands:
            lower, upper = max(band["lower"], x_low), min(band["upper"], x_high)
            if upper > lower:
                axis.axvspan(lower, upper, color="#EFEFEF", zorder=0)
        threshold_values = sorted(
            {
                value
                for band in clean_bands
                for value in (band["lower"], band["upper"])
                if x_low < value < x_high
            }
        )
        for value in threshold_values:
            axis.axvline(value, color="#666666", linestyle="--", linewidth=MIN_LINE_PT, zorder=1)
        label_y = len(rows) - 0.35
        for band in visible_bands:
            midpoint = (max(band["lower"], x_low) + min(band["upper"], x_high)) / 2.0
            axis.text(
                midpoint,
                label_y,
                band["label"],
                ha="center",
                va="top",
                fontsize=FONT_ANNOT,
                color="#444444",
                # Section 4.3: the band label sits on its own backing so the
                # dashed threshold line is not stroked through the glyphs (the
                # r2 psy_hsls DIF figure recorded two label/node collisions).
                bbox={"facecolor": "#EFEFEF", "edgecolor": "none", "pad": 0.4},
            )
        for position, row in zip(positions, rows):
            if row["ci_lower"] is not None and row["ci_upper"] is not None:
                axis.plot(
                    [row["ci_lower"], row["ci_upper"]],
                    [position, position],
                    color=OKABE_ITO["black"],
                    linewidth=MIN_LINE_PT,
                    solid_capstyle="butt",
                    clip_on=False,
                    zorder=2,
                )
            axis.plot(
                [row["effect"]],
                [position],
                marker="o",
                markersize=5.0,
                markerfacecolor=OKABE_ITO["vermillion"] if row["flagged"] else "white",
                markeredgecolor=OKABE_ITO["black"],
                markeredgewidth=1.0,
                linestyle="None",
                clip_on=False,
                zorder=3,
            )
        axis.set_yticks(positions)
        # Section 4.3: long item wording is wrapped so it does not squeeze the
        # axes into a sliver (the r2 psy_hsls DIF figure's x-axis label was then
        # clipped at the figure edge).
        axis.set_yticklabels(
            [_wrap_axis_label(row["item"], max_chars=42) for row in rows],
            fontsize=FONT_TICK,
        )
        axis.set_ylim(-0.7, len(rows) - 0.05)
        axis.set_xlim(x_low, x_high)
        _style_axis(axis)
        axis.set_title(str(group_label), fontsize=FONT_BASE, loc="left", fontweight="bold")
        panel_rows.append(
            {
                "index": len(panel_rows) + 1,
                "title": str(group_label),
                "description": "DIF effect sizes by item for " + str(group_label).lower(),
            }
        )
    flat_axes[-1].set_xlabel(
        _wrap_axis_label(_clean_text(x_label, "x_label")), fontsize=FONT_BASE
    )
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="None", markerfacecolor=OKABE_ITO["vermillion"],
               markeredgecolor=OKABE_ITO["black"], markersize=5, label="Flagged"),
        Line2D([], [], marker="o", linestyle="None", markerfacecolor="white",
               markeredgecolor=OKABE_ITO["black"], markersize=5, label="Not flagged"),
    ]
    _legend(flat_axes[0], n_entries=len(handles), handles=handles, labels=[h.get_label() for h in handles])
    fig.tight_layout()
    hint = {
        "panels": panel_rows,
        "series": [],
        "facets": [{"label": str(label)} for label in cleaned_facets],
        "groups": [{"label": str(label)} for label in cleaned_facets],
        "bands": visible_bands,
        "reference_lines": [
            {"role": "flagging threshold", "style": "dashed", "value": value}
            for value in threshold_values
        ],
        "interval_marks": {
            "drawn": interval_drawn,
            "level": 95 if interval_drawn else None,
            "orientation": "horizontal",
            "width_pt": float(MIN_LINE_PT) if interval_drawn else None,
        },
        "before_after": False,
        "thresholds": threshold_values,
        "facet_ns": facet_ns_clean,
        # Section 4.4: the stated rule is a description of the one registry
        # key the drawn thresholds came from.  The note states it; the release
        # check compares the drawn values against the spec/registry rule.
        "threshold_rule": dict(DIF_DECISION_RULE),
    }
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="dif",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=plot_n,
        values={"facets": cleaned_facets, "bands": clean_bands, "x_domain": [x_low, x_high]},
        tick_labels=[row["item"] for rows in cleaned_facets.values() for row in rows],
        encodings={
            "flagged": {"shape": "filled circle", "color": OKABE_ITO["vermillion"]},
            "not_flagged": {"shape": "open circle"},
            "bands": clean_bands,
            "facets": list(cleaned_facets),
            "interval": "horizontal 95% confidence interval" if interval_drawn else "not drawn",
        },
        binning=None,
        caption_title=title,
        caption_note=note,
        encodings_hint=hint,
        extra={
            "thresholds": clean_bands,
            "facets": list(cleaned_facets),
            "facet_ns": facet_ns_clean,
        },
    )
    return sidecar

# 11. ITR policy values
# ---------------------------------------------------------------------------


def policy_values_plot(
    values: Sequence[Mapping[str, Any]],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    x_label: str = "Estimated policy value (probability of the outcome)",
    reference: Optional[float] = None,
    reference_label: str = "No difference",
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: Optional[float] = None,
) -> dict[str, Any]:
    """Policy values for the learned rule and the comparators, with 95% CIs.

    values: {label, value, ci_lower, ci_upper}. Labels are the policy names a
    reader knows ("Learned rule", "Treat all", "Treat none"), never rule codes.
    """
    apply_style()
    clean_rows = _normalise_interval_rows(
        values,
        label_keys=("label", "policy", "name"),
        estimate_keys=("value", "policy_value", "estimate"),
        ci_keys=(("ci_lower", "ci_upper"), ("lower", "upper")),
        label_field="policy label",
        require_ci=False,
    )
    with_ci = any(row["ci_lower"] is not None for row in clean_rows)
    # "Rows without an interval" is a claim about a MIXED table (some rows
    # drawn, some not); all-missing is a different sentence.
    missing_ci = with_ci and any(row["ci_lower"] is None for row in clean_rows)
    # Section 4.3 (I18): a value gain is a different quantity from a policy
    # value and its interval is two orders of magnitude narrower.  Plotting it
    # on the probability axis made "-.002 [-.006, .002]" invisible and its
    # label read "-0.00"; it gets its own panel and its own axis.
    gain_rows = [
        row
        for row in clean_rows
        if any(token in row["label"].lower() for token in ("gain", "difference", "contrast"))
    ]
    value_rows = [row for row in clean_rows if row not in gain_rows]
    panels_hint: list[dict[str, Any]] = []
    reference_lines: list[dict[str, Any]] = []
    if gain_rows and value_rows:
        value_height = max(1.25, 0.34 * len(value_rows) + 0.65)
        gain_height = max(0.95, 0.34 * len(gain_rows) + 0.55)
        height = (
            float(height)
            if height is not None
            else min(MAX_HEIGHT - 0.2, value_height + gain_height + 0.75)
        )
        width, height = _figsize(width, float(height))
        # Constrained layout reserves room for the long row labels and the
        # value-gain axis label; fixed tight_layout clipped them off the canvas
        # in the fallback-built r2 ITR policy-values figure.
        fig = plt.figure(figsize=(width, height), layout="constrained")
        grid = fig.add_gridspec(
            2,
            1,
            height_ratios=(value_height, gain_height),
        )
        ax_values = fig.add_subplot(grid[0])
        ax_gain = fig.add_subplot(grid[1])
        _draw_interval_axis(
            ax_values,
            value_rows,
            marker_color=OKABE_ITO["vermillion"],
            x_label=_clean_text(x_label, "x_label"),
            reference=reference,
            reference_label=reference_label,
            group_headers=False,
            annotate_values=True,
            value_digits=2,
        )
        ax_values.set_title(
            "Estimated policy values", fontsize=FONT_BASE, loc="left", fontweight="bold"
        )
        gain_label = gain_rows[0]["label"]
        _draw_interval_axis(
            ax_gain,
            gain_rows,
            marker_color=OKABE_ITO["vermillion"],
            x_label="Estimated value gain (" + _clean_text(gain_label, "gain label") + ")",
            reference=0.0,
            reference_label="No difference",
            group_headers=False,
            annotate_values=True,
            value_digits=3,
        )
        ax_gain.set_title(
            "Value gain vs. best constant rule",
            fontsize=FONT_BASE,
            loc="left",
            fontweight="bold",
        )
        panels_hint = [
            {
                "index": 1,
                "title": "Estimated policy values",
                "description": "estimated policy values for each assignment rule, on the probability scale",
            },
            {
                "index": 2,
                "title": "Value gain vs. best constant rule",
                "description": "the value gain of the learned rule over the best constant rule, on its own axis",
            },
        ]
        reference_lines.append(
            {"role": "no difference", "style": "dashed", "value": 0.0}
        )
        if reference is not None:
            reference_lines.append(
                {"role": "no difference", "style": "dashed", "value": reference}
            )
    else:
        height = (
            float(height)
            if height is not None
            else _interval_height(clean_rows, min_height=2.5)
        )
        width, height = _figsize(width, float(height))
        fig, ax = plt.subplots(figsize=(width, height))
        _draw_interval_axis(
            ax,
            clean_rows,
            marker_color=OKABE_ITO["vermillion"],
            x_label=_clean_text(x_label, "x_label"),
            reference=reference,
            reference_label=reference_label,
            group_headers=False,
            annotate_values=True,
        )
        if reference is not None:
            reference_lines.append(
                {"role": "no difference", "style": "dashed", "value": reference}
            )
    if getattr(fig, "get_layout_engine", lambda: None)() is None:
        fig.tight_layout()
    # Section 4.2 (H23): record the panel each row is drawn in, so the axis-fit
    # audit compares a row with the axes it actually sits on (the value gain has
    # its own narrow axis; it is not a policy value on the probability panel).
    recorded_rows: list[dict[str, Any]] = []
    for row in clean_rows:
        recorded = dict(row)
        recorded["panel"] = 2 if (gain_rows and value_rows and any(row is item for item in gain_rows)) else 1
        recorded_rows.append(recorded)
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="policy_values",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values=recorded_rows,
        tick_labels=[row["label"] for row in clean_rows],
        encodings={
            "estimate_marker": {"shape": "circle", "color": OKABE_ITO["vermillion"]},
            "interval": (
                "horizontal 95% confidence interval"
                if with_ci
                else "no confidence interval drawn"
            ),
            "gain_panel": bool(gain_rows and value_rows),
        },
        binning=None,
        caption_title=title,
        caption_note=note,
        encodings_hint={
            "panels": panels_hint,
            "missing_intervals": bool(missing_ci),
            "interval_marks": {
                "drawn": bool(with_ci),
                "level": 95 if with_ci else None,
                "orientation": "horizontal" if with_ci else None,
                "width_pt": float(MIN_LINE_PT) if with_ci else None,
            },
            "reference_lines": reference_lines,
        },
        extra={"reference": reference, "gain_panel": bool(gain_rows and value_rows)},
    )
    return sidecar


# ---------------------------------------------------------------------------
# 12. ITR policy tree
# ---------------------------------------------------------------------------


def _tree_split_text(node: Mapping[str, Any]) -> tuple[str, float, str]:
    """(feature label, threshold, unit suffix) for an internal split node."""
    feature = _clean_text(
        _row_get(node, ("feature", "variable", "split_feature")), "tree split feature"
    )
    threshold = _as_float(
        _row_get(node, ("threshold", "cut", "split_point")),
        f"{feature} threshold",
    )
    unit = _row_get(node, ("unit_label", "unit"), required=False)
    suffix = f" {unit}" if unit else ""
    return feature, float(threshold), suffix


def _tree_leaf_detail(node: Mapping[str, Any]) -> str:
    """The leaf's second line: the value and n the leaf actually records."""
    details: list[str] = []
    value = node.get("value")
    if value is not None:
        try:
            details.append(
                "value = " + _format_value_label(value, digits=2, bounded=True)
            )
        except (TypeError, ValueError):
            pass
    count = node.get("n")
    if count is not None:
        try:
            details.append("n = " + format(_as_count(count, "leaf n"), ","))
        except (TypeError, ValueError):
            pass
    return "; ".join(details)


def _tree_node_label(node: Mapping[str, Any], *, leaf_labels: Sequence[str]) -> str:
    """The label drawn inside a node: action for leaves, feature for splits."""
    if node.get("leaf"):
        action = node.get("action") or node.get("label") or leaf_labels[0]
        detail = _tree_leaf_detail(node)
        return str(action) + ("\n(" + detail + ")" if detail else "")
    feature, _threshold, _suffix = _tree_split_text(node)
    return feature


def policy_tree_plot(
    rule: Mapping[str, Any],
    out_dir: str,
    *,
    id: Any,
    model: Any,
    estimand: Any,
    sample: Any,
    partition: Any = None,
    n: Any,
    leaf_labels: Sequence[str] = ("Prioritize", "Do not prioritize"),
    title: Optional[str] = None,
    note: Optional[str] = None,
    width: float = WIDTH_FULL,
    height: Optional[float] = None,
) -> dict[str, Any]:
    """A learned ITR rule drawn as a tree with readable split labels.

    rule: nested {feature, threshold, [unit_label], left, right} nodes and
    {leaf: true, action, value, [n]} leaves. Splits print the registry feature
    label and the threshold; leaves print the action and its estimated value.
    """
    apply_style()
    if not isinstance(rule, Mapping) or not rule:
        raise PlotContractError("policy_tree_plot needs a rule mapping")
    if not isinstance(leaf_labels, (list, tuple)) or len(leaf_labels) < 2:
        raise PlotContractError("leaf_labels must give at least two readable leaf labels")

    # Section 4.3: lay the tree out by POSITION -- x from an in-order walk, y
    # from depth -- so no two nodes share a position.  The 1f tree put every
    # node at one x (I16): the math-IRT split hid behind the SES box and
    # "Prioritize" was drawn on top of "Do not prioritize".
    layout: list[dict[str, Any]] = []
    edges: list[tuple[str, str, str]] = []  # (parent, child, branch)
    entries: dict[str, dict[str, Any]] = {}

    def collect(node: Mapping[str, Any], depth: int, parent: Optional[str], branch: str) -> str:
        node_id = "n" + str(len(layout))
        entry = {
            "id": node_id,
            "node": node,
            "depth": depth,
            "parent": parent,
            "branch": branch,
        }
        layout.append(entry)
        entries[node_id] = entry
        if parent is not None:
            edges.append((parent, node_id, branch))
        if node.get("leaf"):
            return node_id
        left = node.get("left")
        right = node.get("right")
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            raise PlotContractError(
                "every internal tree node needs left and right child mappings"
            )
        entry["left_id"] = collect(left, depth + 1, node_id, "left")
        entry["right_id"] = collect(right, depth + 1, node_id, "right")
        return node_id

    root_id = collect(rule, 0, None, "")
    depth_max = max(entry["depth"] for entry in layout)
    if depth_max > 5:
        raise PlotContractError("the rule tree is deeper than 5 levels; draw a pruned rule")

    next_leaf_slot = [0]

    def place(node_id: str) -> float:
        """In-order x: leaves take consecutive slots, a split sits between its
        two children.  Same-depth nodes are in disjoint spans, so positions
        are distinct."""
        entry = entries[node_id]
        node = entry["node"]
        if node.get("leaf"):
            x = float(next_leaf_slot[0])
            next_leaf_slot[0] += 1
            entry["x"] = x
            return x
        left_x = place(entry["left_id"])
        right_x = place(entry["right_id"])
        x = (left_x + right_x) / 2.0
        entry["x"] = x
        return x

    place(root_id)
    positions: dict[str, tuple[float, float]] = {
        entry["id"]: (float(entry["x"]), float(depth_max - entry["depth"]))
        for entry in layout
    }
    if len(positions) != len({(round(x, 9), round(y, 9)) for x, y in positions.values()}):
        raise PlotContractError("two tree nodes share a position; the layout is degenerate")

    height = (
        float(height)
        if height is not None
        else min(MAX_HEIGHT - 0.2, max(2.8, 1.15 + 0.95 * (depth_max + 1)))
    )
    width, height = _figsize(width, float(height))
    fig, ax = plt.subplots(figsize=(width, height))
    for parent_id, child_id, branch in edges:
        parent_x, parent_y = positions[parent_id]
        child_x, child_y = positions[child_id]
        ax.plot(
            [parent_x, child_x],
            [parent_y, child_y],
            color=OKABE_ITO["black"],
            linewidth=MIN_LINE_PT,
            zorder=1,
        )
    for entry in layout:
        x, y = positions[entry["id"]]
        text = _tree_node_label(entry["node"], leaf_labels=leaf_labels)
        is_leaf = bool(entry["node"].get("leaf"))
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=FONT_ANNOT,
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor=OKABE_ITO["bluish_green"] if is_leaf else "white",
                edgecolor=OKABE_ITO["black"],
                linewidth=MIN_LINE_PT,
            ),
            zorder=2,
        )
    # Section 4.3: label every branch with the split condition it applies.
    branch_labels: list[str] = []
    for parent_id, child_id, branch in edges:
        parent_entry = entries[parent_id]
        node = parent_entry["node"]
        feature, threshold, suffix = _tree_split_text(node)
        condition = ("<= " if branch == "left" else "> ") + f"{threshold:g}" + suffix
        branch_labels.append(feature + " " + condition)
        parent_x, parent_y = positions[parent_id]
        child_x, child_y = positions[child_id]
        midpoint_x = (parent_x + child_x) / 2.0
        midpoint_y = (parent_y + child_y) / 2.0
        offset = 0.12
        if branch == "left":
            ax.text(
                midpoint_x - offset,
                midpoint_y + 0.06,
                "<= " + f"{threshold:g}" + suffix,
                ha="right",
                va="center",
                fontsize=FONT_ANNOT,
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="white",
                    edgecolor="none",
                ),
                zorder=3,
            )
        else:
            ax.text(
                midpoint_x + offset,
                midpoint_y + 0.06,
                "> " + f"{threshold:g}" + suffix,
                ha="left",
                va="center",
                fontsize=FONT_ANNOT,
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="white",
                    edgecolor="none",
                ),
                zorder=3,
            )
    xs = [x for x, _ in positions.values()]
    ys = [y for _, y in positions.values()]
    margin_x = max(0.5, 0.35 * (max(xs) - min(xs) + 1.0))
    ax.set_xlim(min(xs) - margin_x, max(xs) + margin_x)
    ax.set_ylim(min(ys) - 0.85, max(ys) + 0.85)
    ax.set_axis_off()
    split_labels: list[str] = []
    for entry in layout:
        if entry["node"].get("leaf"):
            continue
        feature, threshold, suffix = _tree_split_text(entry["node"])
        split_labels.append(feature + " <= " + f"{threshold:g}" + suffix)
    leaf_text = [
        _tree_node_label(entry["node"], leaf_labels=leaf_labels).replace("\n", " ")
        for entry in layout
        if entry["node"].get("leaf")
    ]
    leaf_values = _tree_leaf_states(rule)
    leaf_facts = {
        "leaf_values_recorded": any(leaf.get("value") is not None for leaf in leaf_values),
        "leaf_ns_recorded": any(leaf.get("n") is not None for leaf in leaf_values),
    }
    fig.tight_layout()
    sidecar = _finish(
        fig,
        out_dir,
        figure_id=id,
        kind="policy_tree",
        model=model,
        estimand=estimand,
        sample=sample,
        partition=partition,
        n=n,
        values=dict(rule),
        tick_labels=leaf_text or split_labels or ["Learned rule"],
        encodings={
            "internal_node": {"shape": "rounded box", "meaning": "covariate split"},
            "leaf_node": {
                "fill": OKABE_ITO["bluish_green"],
                "meaning": "recommended action and its recorded value/n",
            },
            "edges": "decision path",
            "branch_labels": branch_labels,
            **leaf_facts,
        },
        binning=None,
        caption_title=title,
        caption_note=note,
        encodings_hint={
            "panels": [
                {
                    "index": 1,
                    "title": "",
                    "description": "the learned treatment rule",
                }
            ],
            **leaf_facts,
        },
        extra={
            "split_labels": split_labels,
            "leaf_labels": leaf_text,
            "branch_labels": branch_labels,
            "leaf_values_recorded": leaf_facts["leaf_values_recorded"],
            "leaf_ns_recorded": leaf_facts["leaf_ns_recorded"],
        },
    )
    return sidecar


# ---------------------------------------------------------------------------
# sklearn export_text -> policy_tree_plot rule mapping
# ---------------------------------------------------------------------------

_TREE_LINE = re.compile(r"^(?P<prefix>(?:\|\s{3})*)\|---\s+(?P<body>.+?)\s*$")
_TREE_OPERATOR = re.compile(
    r"^(?P<feature>.+?)\s*(?P<op><=|>=|>|<)\s*(?P<threshold>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)$"
)
_TREE_CLASS = re.compile(r"^class:\s*(?P<label>.+)$")


def policy_rule_from_text(
    text: Any,
    *,
    feature_labels: Optional[Mapping[str, str]] = None,
    class_actions: Optional[Mapping[Any, str]] = None,
    unit_label: Optional[str] = None,
) -> dict[str, Any]:
    """Parse sklearn.tree.export_text output into policy_tree_plot's rule dict.

    The 1d analyst recorded the learned rule only as
    results.estimates.M6.policy_rule_text (the export_text string), so the tree
    display needs a deterministic parser. feature_labels maps the fitted
    covariate key to its registry label; a raw code that is not mapped is
    refused (the figure contract forbids raw codes). class_actions maps the
    estimator's class label to the readable action ("1" -> Prioritize by
    default, "0" -> Do not prioritize).
    """
    raw_text = str(text or "")
    lines = [line for line in raw_text.splitlines() if line.strip()]
    if not lines:
        raise PlotContractError("policy_rule_from_text needs a non-empty export_text string")
    entries: list[tuple[int, str]] = []
    for line in lines:
        match = _TREE_LINE.match(line)
        if not match:
            raise PlotContractError(f"policy_rule_from_text cannot parse line {line!r}")
        indent = match.group("prefix").count("|")
        entries.append((indent, match.group("body").strip()))
    labels = dict(feature_labels or {})
    actions = {
        str(key).strip(): str(value)
        for key, value in (class_actions or {"1": "Prioritize", "0": "Do not prioritize"}).items()
    }
    stack: list[dict[str, Any]] = []
    root: Optional[dict[str, Any]] = None
    for indent, body in entries:
        class_match = _TREE_CLASS.match(body)
        if class_match:
            if not stack:
                raise PlotContractError("policy_rule_from_text: tree has no root split")
            label = class_match.group("label").strip()
            action = actions.get(label)
            if action is None:
                raise PlotContractError(
                    f"policy_rule_from_text: class label {label!r} has no readable action; "
                    "pass class_actions"
                )
            parent = stack[-1]["node"]
            leaf_node: dict[str, Any] = {"leaf": True, "action": action}
            if stack[-1]["branch"] == "left" and "left" not in parent:
                parent["left"] = leaf_node
            elif "right" not in parent:
                parent["right"] = leaf_node
            elif "left" not in parent:
                parent["left"] = leaf_node
            else:
                raise PlotContractError(
                    "policy_rule_from_text: a split has more than two children"
                )
            continue
        split_match = _TREE_OPERATOR.match(body)
        if not split_match:
            raise PlotContractError(f"policy_rule_from_text cannot parse node {body!r}")
        op = split_match.group("op")
        feature = split_match.group("feature").strip()
        threshold = float(split_match.group("threshold"))
        if op in (">", ">="):
            # A > line is the right-branch marker of the split at the same
            # indent (sklearn prints the split after its left subtree).
            while stack and stack[-1]["indent"] > indent:
                stack.pop()
            marker = next(
                (entry for entry in reversed(stack) if entry["indent"] == indent), None
            )
            if marker is None:
                raise PlotContractError(
                    "policy_rule_from_text: a > branch has no matching split line"
                )
            if marker["raw_feature"] != feature or abs(marker["node"]["threshold"] - threshold) > 1e-6:
                raise PlotContractError(
                    "policy_rule_from_text: the > branch does not match its split line"
                )
            marker["branch"] = "right"
            continue
        while stack and stack[-1]["indent"] >= indent:
            stack.pop()
        if feature in labels:
            feature_label = labels[feature]
        elif looks_like_raw_code(feature):
            raise PlotContractError(
                f"policy_rule_from_text: feature {feature!r} is a raw code; pass a "
                "feature_labels mapping from the dataset registry"
            )
        else:
            feature_label = feature
        node: dict[str, Any] = {"feature": feature_label, "threshold": threshold}
        if unit_label:
            node["unit_label"] = str(unit_label)
        if not stack:
            if root is not None:
                raise PlotContractError("policy_rule_from_text: more than one root split")
            root = node
        else:
            parent = stack[-1]["node"]
            if "left" not in parent:
                parent["left"] = node
            elif "right" not in parent:
                parent["right"] = node
            else:
                raise PlotContractError(
                    "policy_rule_from_text: a split has more than two children"
                )
        stack.append(
            {
                "indent": indent,
                "node": node,
                "branch": "left",
                "raw_feature": feature,
            }
        )
    if root is None:
        raise PlotContractError("policy_rule_from_text: the text holds no split")

    def validate(node: dict[str, Any]) -> None:
        if node.get("leaf"):
            return
        if "left" not in node or "right" not in node:
            raise PlotContractError("policy_rule_from_text: every split needs two children")
        validate(node["left"])
        validate(node["right"])

    validate(root)
    return root


# ---------------------------------------------------------------------------
# Interface aliases (names listed in docs/PHASE1E_INTERFACES.md section 4)
# ---------------------------------------------------------------------------

forest = forest_plot
love = love_plot
overlap = overlap_plot
calibration = calibration_plot
roc_pr = roc_pr_plot
attribution = attribution_plot
partial_dependence = partial_dependence_plot
psychometric_info = psychometric_info_plot
policy_values = policy_values_plot
policy_tree = policy_tree_plot
