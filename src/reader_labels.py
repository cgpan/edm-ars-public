"""One reader label per variable, from one producer (PHASE1I section 4.2 I23).

The same variable was printed in three different styles: raw codes in figures
("X1 Mathematics standardized theta score"), wave-prefixed registry labels in
prose ("X1 Scale of student's mathematics self-efficacy"), and NCES shorthand
in table rows ("Ph.D/M.D/Law/other high lvl prof degree").  Every reader-facing
producer now calls this module, so one general rule decides the wording:

* drop the wave prefix: "X1 ", "BY ", "W1 ", "F3 "...;
* drop the "Scale of student's" frame but keep the construct;
* spell out the NCES abbreviations: "lvl" -> "level", "prof" -> "professional";
* where an item bank carries item wording, use the wording, never the code;
* a raw code inside a registry label is resolved from the labels map (or
  dropped), so a reader-facing label never carries one;
* estimator ids M1-M10 become the method-registry name ("regression
  adjustment", "propensity-score matching"), never the id.

The registry itself stays the single source of wording: this module only
normalises it, and HO-3 variables get their labels from the same rule at batch
time (nobody writes an HO-3 label by hand).
"""
from __future__ import annotations

import os
import re
from typing import Any, Mapping, Optional

#: A wave prefix: X1, BY, W1, F3, S2 ... followed by a space.
_WAVE_PREFIX = re.compile(r"^[A-Z]{1,3}\d{1,3}[A-Z]*\s+")
#: The psychometric frame: "Scale of student's mathematics self-efficacy".
_SCALE_FRAME = re.compile(
    r"^(?:the\s+)?scale\s+of\s+(?:the\s+)?student(?:'s|s'?)?\s+", re.IGNORECASE
)
_COMPOSITE_SUFFIX = re.compile(r"[-\s]*composite$", re.IGNORECASE)
_QUINTILE_CODING = re.compile(r"^quintile coding of\s+(.+)$", re.IGNORECASE)
_EMBEDDED_CODE = re.compile(r"\b[A-Z]{1,3}\d{1,3}[A-Z0-9_]*\b")
_ABBREVIATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\blvl\b", re.IGNORECASE), "level"),
    (re.compile(r"\bprof\b", re.IGNORECASE), "professional"),
)
#: The method registry: skill id -> reader-facing family name.  The ids come
#: from src/task_template.py's _METHOD_SKILL_NAMES; the wording is the skill's
#: own name without the "causal-" layer prefix, with the compounds the owner
#: named kept as compounds ("propensity-score").
_METHOD_SKILL_LABELS: dict[str, str] = {
    "causal-regression-adjustment": "regression adjustment",
    "causal-propensity-score-matching": "propensity-score matching",
    "causal-inverse-probability-weighting": "inverse-probability weighting",
    "causal-aipw-tmle": "AIPW / TMLE",
    "causal-forest-cate": "causal forest",
    "causal-itr-policy-learning": "policy learning",
    "causal-itr-policy-value-evaluation": "policy-value evaluation",
    "causal-did-cross-cohort": "difference-in-differences",
}
_METHOD_IDS: dict[str, str] = {
    "M1": "causal-regression-adjustment",
    "M2": "causal-propensity-score-matching",
    "M3": "causal-inverse-probability-weighting",
    "M4": "causal-aipw-tmle",
    "M5": "causal-forest-cate",
    "M6": "causal-itr-policy-learning",
    "M7": "causal-itr-policy-value-evaluation",
    "M8": "causal-regression-adjustment",
    "M9": "causal-did-cross-cohort",
    "M10": "causal-did-cross-cohort",
}
_METHOD_ID_RE = re.compile(r"^\s*M(\d{1,2})\b[\s:.-]*", re.IGNORECASE)
_METHOD_TEXT_RE = re.compile(r"^\s*(.*?)\s*(?:\(|$)")


def _expand_abbreviations(text: str) -> str:
    for pattern, replacement in _ABBREVIATIONS:
        text = pattern.sub(replacement, text)
    return text


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip(" :,;-")
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def _active_raw_code_set() -> Any:
    try:
        from src import raw_codes as _raw_codes
    except ImportError:
        return None
    return _raw_codes.active_code_set()


def reader_label(
    variable: Optional[str] = None,
    registry_label: Optional[str] = None,
    item_wording: Optional[str] = None,
    labels: Optional[Mapping[str, str]] = None,
) -> str:
    """The one reader-facing label for a variable or item.

    'item_wording' wins when an item bank carries wording; otherwise the
    registry label is normalised; otherwise the variable name is humanised.
    'labels' resolves a code embedded inside the registry label (X1SESQ5) and
    is optional so this function stays usable while the map is built.
    """
    if item_wording is not None and str(item_wording).strip():
        # Item wording is the registry's reader text already: use it verbatim
        # (the item table prints the bank's short wording, not "Item N").
        return re.sub(r"\s+", " ", str(item_wording)).strip()
    elif registry_label is not None and str(registry_label).strip():
        text = str(registry_label).strip()
    else:
        text = str(variable or "").strip()
    active = _active_raw_code_set()
    text = _WAVE_PREFIX.sub("", text)
    if active is not None and active.leading_prefix_pattern is not None:
        text = active.leading_prefix_pattern.sub("", text)
    text = _SCALE_FRAME.sub("", text)
    text = _COMPOSITE_SUFFIX.sub("", text)
    text = _expand_abbreviations(text)
    if labels:
        text = _EMBEDDED_CODE.sub(
            lambda match: str(labels.get(match.group(0)) or ""), text
        )
        if active is not None and active.all_pattern is not None:
            text = active.all_pattern.sub(
                lambda match: "" if match.group(0) == str(variable or "") else str(labels.get(match.group(0)) or ""),
                text,
            )
    else:
        text = _EMBEDDED_CODE.sub("", text)
        if active is not None and active.all_pattern is not None:
            text = active.all_pattern.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    quintile = _QUINTILE_CODING.match(text)
    if quintile:
        text = quintile.group(1).strip() + " (quintile coding)"
    text = _tidy(text)
    return text


def reader_display_text(text: Any) -> str:
    """Normalise a reader-facing display string that may carry a wave prefix.

    Figure tick labels record "X1 Mathematics standardized theta score"; the
    same rule drops the prefix and spells out the abbreviations.  A label that
    already starts with words is returned unchanged (apart from the
    abbreviations), so the function is safe on table rows and notes too.
    """
    return reader_label(None, str(text or ""))


def estimator_label(name: Any = None, method_name: Any = None) -> str:
    """The reader-facing name of one estimator, never its M id.

    The rows record either an id ("M2") or a method_name that starts with one
    ("M1 regression-adjustment (ATT via marginal standardization)").  The
    family name comes from the method registry; an unknown recorded phrase is
    kept, with its id and hyphens normalised, so nothing is fabricated.
    """
    raw = str(method_name or "").strip()
    match = _METHOD_ID_RE.match(raw)
    estimator_id = ""
    if match:
        estimator_id = "M" + match.group(1)
        raw = raw[match.end():].strip()
    elif "method_name" not in ("",) and name is not None:
        raw = str(name or "").strip()
        if re.fullmatch(r"M\d{1,2}", raw):
            estimator_id = raw
            raw = ""
    # Phase 1j N2: the additive M1 kept beside the interacted M1 is a labelled
    # sensitivity, and its record key (M1_additive) is not an estimator id.
    if not estimator_id and re.search(r"(?i)_additive$", str(name or "").strip()):
        return "Additive regression adjustment (sensitivity)"
    if not raw and estimator_id:
        skill = _METHOD_IDS.get(estimator_id)
        return _tidy(_METHOD_SKILL_LABELS.get(skill or "", "")) or estimator_id
    family = _METHOD_TEXT_RE.match(raw).group(1) if raw else ""
    normalised = re.sub(r"[-_]+", " ", family).lower().strip()
    # The synonym lookup also reads "/" as a space: the Analyst's
    # "AIPW/TMLE" printed "Aipw/tmle" (batch 35).
    lookup = re.sub(r"\s+", " ", re.sub(r"[-_/]+", " ", family)).lower().strip()
    # Short recorded forms ("M3 IPW", "M4 AIPW") map to the registry family.
    # Batch 35: a record that names AIPW alone is labelled AIPW, TMLE alone
    # TMLE; the engine's M4 is "augmented inverse-probability weighting
    # (ATT, cross-fitted)" in all nine recorded engine runs and was printed
    # "AIPW / TMLE". A record naming both, or an id with no recorded method,
    # keeps the family's name.
    synonyms = {
        "ipw": "inverse-probability weighting",
        "inverse probability weighting": "inverse-probability weighting",
        "aipw": "AIPW",
        "aipw tmle": "AIPW / TMLE",
        "tmle": "TMLE",
        "augmented inverse probability weighting": "AIPW",
        "targeted maximum likelihood estimation": "TMLE",
        "targeted maximum likelihood": "TMLE",
        "psm": "propensity-score matching",
        "propensity score matching": "propensity-score matching",
        "matching": "propensity-score matching",
        "regression adjustment": "regression adjustment",
        "regressionadjustment": "regression adjustment",
        "causal forest": "causal forest",
        "cate": "causal forest",
        "policy learning": "policy learning",
        "policy value evaluation": "policy-value evaluation",
        "difference in differences": "difference-in-differences",
    }
    for candidate in (normalised, lookup):
        if candidate in synonyms:
            return _tidy(synonyms[candidate])
    for skill_label in _METHOD_SKILL_LABELS.values():
        if normalised == re.sub(r"[-_]+", " ", skill_label).lower():
            return _tidy(skill_label)
    # A recorded phrase can lead with the registry family and carry the
    # estimand parenthetical already removed by _METHOD_TEXT_RE.
    for skill_label in _METHOD_SKILL_LABELS.values():
        lead = re.sub(r"[-_]+", " ", skill_label).lower()
        if normalised.startswith(lead):
            return _tidy(skill_label)
    return _tidy(normalised.replace("  ", " ")) or (_tidy(estimator_id) if estimator_id else "Estimator")


def _registry_data(output_dir: Optional[str], data_report: Optional[dict[str, Any]]) -> dict[str, Any]:
    """The dataset registry, through the one existing loader (no second copy)."""
    try:
        from src import tables

        return tables._registry_dataset(output_dir, data_report) or {}
    except Exception:  # noqa: BLE001 - labels are presentation, never fatal
        return {}


def reader_label_map(
    output_dir: Optional[str] = None,
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """variable/item code -> the one reader label, from the registry.

    Registry variables first, then item-bank item wording (which wins for an
    item code).  A label that embeds another variable's code is resolved from
    the same map; a second pass keeps the result deterministic.
    """
    data = _registry_data(output_dir, data_report)
    if not data:
        return {}
    labels: dict[str, str] = {}
    raw_variables: dict[str, str] = {}
    try:
        from src import tables

        tables._collect_raw_variable_labels(data.get("variables"), raw_variables)
    except Exception:  # noqa: BLE001 - fall back to an empty map
        raw_variables = {}
    for variable, registry_label in sorted(raw_variables.items()):
        labels[variable] = reader_label(variable, registry_label)
    # Resolve labels that embed another variable's code (X1SESQ5 -> X1SES).
    for variable, registry_label in sorted(raw_variables.items()):
        labels[variable] = reader_label(variable, registry_label, labels=labels)
    for bank in (data.get("item_banks") or {}).values():
        if not isinstance(bank, dict):
            continue
        item_labels = bank.get("item_labels") or {}
        if not isinstance(item_labels, dict):
            continue
        for item, wording in item_labels.items():
            if isinstance(item, str) and isinstance(wording, str) and wording.strip():
                labels[item] = reader_label(item, item_wording=wording, labels=labels)
    return labels


def label_for_cell(output_dir: str) -> dict[str, str]:
    """The reader labels for a recorded run directory (registry + data_report)."""
    data_report: dict[str, Any] = {}
    path = os.path.join(str(output_dir), "data_report.json")
    try:
        import json

        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            data_report = payload
    except (OSError, ValueError):
        data_report = {}
    return reader_label_map(output_dir, data_report)


def reader_text(text: Any, labels: Mapping[str, str]) -> str:
    """Replace every known raw code in a reader-facing string with its label."""
    value = str(text if text is not None else "")
    if not labels:
        return value
    for code in sorted(labels, key=len, reverse=True):
        if code and code in value:
            value = re.sub(
                r"(?<![A-Za-z0-9_])" + re.escape(code) + r"(?![A-Za-z0-9_])",
                lambda _m, replacement=labels[code]: replacement,
                value,
            )
    return value
