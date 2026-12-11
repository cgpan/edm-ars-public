"""Deterministic SPSS (.sav / .zsav) extraction (Phase 1j batch 55b, class B).

The dataset stage's part 2: the SPSS branch of deterministic extraction.
Reads only the raw columns named by the research spec, registry, protected
attributes, followed derived-variable sources, and optional subset filter;
empties cells declared missing by the SPSS file, listed in the variable's own
registry ``missing_codes``, or blank text; builds declared derived columns;
and writes ``analytic_input.csv`` and ``data_manifest.json``.

Every stop raises ``SpssExtractionStop`` before any file is written and before
any model call. ``pyreadstat`` is imported lazily inside ``extract_spss_input``
so the CSV path is untouched and tests can spy on ``pyreadstat.read_sav``.
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

import pandas as pd

from src.data_extraction import (
    ExtractionResult,
    _code_text,
    _declaration_manifest,
    _sha256,
    brr_design_columns,
    collect_variables,
    own_missing_codes,
    registry_variables,
)
from src.dataset_adapter import DatasetAdapter
from src.derived_recipes import (
    DerivedVariableError,
    RecipeError,
    apply_derived,
    check_analytic_input_frame,
    resolve_derived_variables,
    spec_role_variables,
)
from src.treatment_facts import compute

__all__ = [
    "SpssExtractionStop",
    "CELL_CAP",
    "LIKE_MISSING_PHRASES",
    "DATE_FORMATS",
    "MISSING_RULE_DECLARED",
    "UNDECLARED_LIKE_MISSING_RULE",
    "fold_file_label",
    "extract_spss_input",
]


class SpssExtractionStop(DerivedVariableError):
    """A plain stop of the SPSS extraction branch, raised before any model call."""


CELL_CAP = 50_000_000

LIKE_MISSING_PHRASES = (
    "MISSING",
    "INVALID",
    "OMITTED",
    "NOT APPLICABLE",
    "NOT REACHED",
    "VALID SKIP",
    "NO RESPONSE",
    "NOT ADMINISTERED",
)

DATE_FORMATS = frozenset(
    {
        "DATE",
        "ADATE",
        "EDATE",
        "JDATE",
        "SDATE",
        "QYR",
        "MOYR",
        "WKYR",
        "DATETIME",
        "YMDHMS",
        "TIME",
        "MTIME",
        "DTIME",
    }
)

MISSING_RULE_DECLARED = (
    "In every variable, the values and the ranges the data file declares as "
    "missing, and the codes the variable's own registry entry lists, were "
    "read as no value; so was a blank value in a text variable."
)

UNDECLARED_LIKE_MISSING_RULE = (
    "A code the data file labels like missing (a label that holds MISSING, "
    "INVALID, OMITTED, NOT APPLICABLE, NOT REACHED, VALID SKIP, NO RESPONSE "
    "or NOT ADMINISTERED, in any case), but does not declare as missing, and "
    "that the variable's own registry entry does not list, stayed a value and "
    "is counted by column under undeclared_like_missing; in a role variable, "
    "or in a source of a derived role variable, it stopped the run. A label "
    "outside these words is not seen, and a real value whose label holds one "
    "of them is counted as one. A blank text value is never counted here: "
    "it is no value, whatever its label."
)


def _code(x: Any) -> Any:
    """A declared code or bound as written out: an int when whole."""
    if isinstance(x, float):
        if math.isnan(x):
            return None
        if math.isinf(x):
            return "HIGHEST" if x > 0 else "LOWEST"
        if x.is_integer():
            return int(x)
        return float(x)
    return x


def _format_code(code: Any) -> str:
    """Write a code for a stop message: numbers via _code, text in single quotes."""
    if isinstance(code, str):
        return f"'{code}'"
    return str(_code(code))


def _is_registry_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass
class _DeclaredMissing:
    values: list[Any] = field(default_factory=list)
    ranges: list[tuple[Any, Any]] = field(default_factory=list)

    @classmethod
    def from_meta(cls, raw_ranges: Any, *, is_text: bool) -> "_DeclaredMissing":
        out = cls()
        for item in raw_ranges or ():
            if not isinstance(item, Mapping):
                continue
            lo = item.get("lo")
            hi = item.get("hi")
            if lo == hi:
                out.values.append(lo)
            elif not is_text:
                out.ranges.append((lo, hi))
        return out

    def is_empty(self) -> bool:
        return not self.values and not self.ranges

    def matches_value(self, value: Any, *, is_text: bool) -> bool:
        if pd.isna(value):
            return False
        if is_text:
            if not isinstance(value, str):
                return False
            target = value.rstrip()
            return any(
                isinstance(declared, str) and target == declared.rstrip()
                for declared in self.values
            )
        try:
            num = float(value)
        except (TypeError, ValueError):
            return False
        if math.isnan(num):
            return False
        for declared in self.values:
            try:
                if num == float(declared):
                    return True
            except (TypeError, ValueError):
                continue
        for lo, hi in self.ranges:
            try:
                if float(lo) <= num <= float(hi):
                    return True
            except (TypeError, ValueError):
                continue
        return False

    def mask_numeric(self, numbers: pd.Series) -> pd.Series:
        mask = pd.Series(False, index=numbers.index, dtype=bool)
        if self.values:
            vals: list[float] = []
            for declared in self.values:
                try:
                    vals.append(float(declared))
                except (TypeError, ValueError):
                    continue
            if vals:
                mask = mask | numbers.isin(vals).fillna(False).astype(bool)
        for lo, hi in self.ranges:
            try:
                lo_f, hi_f = float(lo), float(hi)
            except (TypeError, ValueError):
                continue
            in_range = (numbers >= lo_f) & (numbers <= hi_f)
            mask = mask | in_range.fillna(False).astype(bool)
        return mask

    def mask_text(self, stripped: pd.Series, non_null: pd.Series) -> pd.Series:
        if not self.values:
            return pd.Series(False, index=stripped.index, dtype=bool)
        targets = {
            declared.rstrip()
            for declared in self.values
            if isinstance(declared, str)
        }
        if not targets:
            return pd.Series(False, index=stripped.index, dtype=bool)
        return (non_null & stripped.isin(targets).fillna(False)).astype(bool)

    def to_manifest(self) -> dict[str, Any]:
        return {
            "values": [_code(v) for v in self.values],
            "ranges": [[_code(lo), _code(hi)] for lo, hi in self.ranges],
        }


def _add_checked_name(target: set[str], value: Any) -> None:
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            target.add(cleaned)


def _subset_config(registry: Mapping[str, Any]) -> tuple[Optional[str], Any]:
    subset = registry.get("subset")
    if not isinstance(subset, Mapping) or not subset:
        return None, None
    raw_var = subset.get("variable")
    if isinstance(raw_var, str) and raw_var.strip():
        return raw_var.strip(), subset.get("value")
    return None, None


def _collect_checked_names(
    spec: Mapping[str, Any],
    registry: Mapping[str, Any],
    adapter: DatasetAdapter,
    followed: Mapping[str, Mapping[str, Any]],
    subset_var: Optional[str],
) -> set[str]:
    names: set[str] = set()
    for name in spec_role_variables(spec):
        if name not in followed:
            _add_checked_name(names, name)
    for declaration in followed.values():
        for source in declaration.get("source_columns") or []:
            _add_checked_name(names, source)
    design = registry.get("survey_design")
    if isinstance(design, Mapping):
        cluster = design.get("cluster")
        if isinstance(cluster, Mapping):
            _add_checked_name(names, cluster.get("id_variable"))
            reconstructed = cluster.get("reconstructed_from")
            if isinstance(reconstructed, (list, tuple)):
                for item in reconstructed:
                    _add_checked_name(names, item)
        for role in ("weights", "strata", "psu"):
            block = design.get(role)
            if isinstance(block, Mapping):
                variables = block.get("variables")
                if isinstance(variables, (list, tuple)):
                    for item in variables:
                        _add_checked_name(names, item)
                _add_checked_name(names, block.get("id_variable"))
    for name in adapter.get_protected_attributes() or []:
        _add_checked_name(names, name)
    if subset_var is not None:
        _add_checked_name(names, subset_var)
    return names


def _check_names(names: set[str], header: list[str], filename: str) -> None:
    header_set = set(header)
    lower_to_first: dict[str, str] = {}
    for col in header:
        key = col.lower()
        if key not in lower_to_first:
            lower_to_first[key] = col
    for name in sorted(names):
        if name in header_set:
            continue
        spelling = lower_to_first.get(name.lower())
        if spelling is not None:
            raise SpssExtractionStop(
                f"In {filename}, {name} is spelled {spelling}."
            )
        raise SpssExtractionStop(f"{name} is not a variable of {filename}.")


def _treatment_source_columns(
    spec: Mapping[str, Any],
    followed: Mapping[str, Mapping[str, Any]],
) -> set[str]:
    if spec.get("task_type") not in ("causal_soo", "causal_itr"):
        return set()
    raw_treatment = spec.get("treatment")
    treatment_name: Optional[str] = None
    if isinstance(raw_treatment, Mapping):
        cand = raw_treatment.get("variable")
        if isinstance(cand, str) and cand.strip():
            treatment_name = cand.strip()
    elif isinstance(raw_treatment, str) and raw_treatment.strip():
        treatment_name = raw_treatment.strip()
    if treatment_name is None:
        return set()
    if treatment_name in followed:
        sources: set[str] = set()
        for src_col in followed[treatment_name].get("source_columns") or []:
            if isinstance(src_col, str) and src_col.strip():
                sources.add(src_col.strip())
        return sources
    return {treatment_name}


def fold_file_label(value: Any) -> str | None:
    """Fold a value label from a data file to one line, capped at 80 chars.

    Every whitespace character (``str.isspace``: line breaks, tabs, the
    no-break space and the line separator among them) becomes a space; every
    other character of Unicode category Cc or Cf (control and format marks,
    such as a zero-width space or a direction override) is removed; runs of
    spaces fold to one and the ends are stripped. Over 80 characters, the
    first 77 (right-stripped) and ``...``. Phase 1j batch 56e+f, class B.
    """
    if value is None:
        return None
    kept = []
    for ch in str(value):
        if ch.isspace():
            kept.append(" ")
        elif unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        else:
            kept.append(ch)
    text = " ".join("".join(kept).split())
    if not text:
        return None
    if len(text) > 80:
        text = text[:77].rstrip() + "..."
    return text


def _manifest_value_labels(
    frame_columns: Any,
    role_variables: Mapping[str, str],
    value_labels_map: Mapping[str, Mapping[Any, Any]],
) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    """Folded file value labels for spec columns in the extract, capped at 30."""
    cap = 30
    labels_out: dict[str, dict[str, str]] = {}
    left_out: dict[str, int] = {}
    for name in frame_columns:
        if name not in role_variables:
            continue
        col_labels = value_labels_map.get(name)
        if not isinstance(col_labels, Mapping):
            continue
        numeric_items: list[tuple[float, str, str]] = []
        text_items: list[tuple[str, str]] = []
        for code, label in col_labels.items():
            if isinstance(code, (bool, bytes)):
                continue
            folded = fold_file_label(label)
            if folded is None:
                continue
            if isinstance(code, str):
                folded_code = fold_file_label(code)
                if folded_code is None:
                    continue
                text_items.append((folded_code, folded))
            else:
                try:
                    num = float(code)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(num):
                    continue
                numeric_items.append((num, _code_text(num), folded))
        numeric_items.sort(key=lambda item: item[0])
        text_items.sort(key=lambda item: item[0])
        ordered: list[tuple[str, str]] = []
        seen: set[str] = set()
        for _, key, folded in numeric_items:
            if key not in seen:
                seen.add(key)
                ordered.append((key, folded))
        for key, folded in text_items:
            if key not in seen:
                seen.add(key)
                ordered.append((key, folded))
        if not ordered:
            continue
        labels_out[name] = dict(ordered[:cap])
        if len(ordered) > cap:
            left_out[name] = len(ordered) - cap
    return labels_out, left_out


def _treatment_value_labels(
    spec: Mapping[str, Any],
    derived_manifest: Mapping[str, Mapping[str, Any]],
    value_labels_map: Mapping[str, Mapping[Any, Any]],
) -> dict[str, str]:
    """Folded file value labels for the treatment's source column.

    Mirrors ``src/treatment_facts.py:122`` for a treatment given as a string
    or ``{"variable": ...}`` mapping (``treatment_facts._role`` also accepts a
    list via ``spec_role_variables``, which this helper does not), and mirrors
    ``src/treatment_facts.py:139-141`` (choosing the single source column of a
    derived treatment, or the treatment column itself): the missing-treatment
    reasons are read from one column, so the labels are that column's alone.
    """
    raw_treatment = spec.get("treatment")
    treatment_name: Optional[str] = None
    if isinstance(raw_treatment, Mapping):
        cand = raw_treatment.get("variable")
        if isinstance(cand, str) and cand.strip():
            treatment_name = cand.strip()
    elif isinstance(raw_treatment, str) and raw_treatment.strip():
        treatment_name = raw_treatment.strip()
    if treatment_name is None:
        return {}
    declaration = derived_manifest.get(treatment_name) or {}
    sources = [str(name) for name in (declaration.get("source_columns") or [])]
    source_column = sources[0] if len(sources) == 1 else treatment_name
    col_labels = value_labels_map.get(source_column)
    if not isinstance(col_labels, Mapping):
        return {}
    out: dict[str, str] = {}
    for code, label in col_labels.items():
        if isinstance(code, (bool, str, bytes)) or label is None:
            continue
        try:
            num = float(code)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        folded = fold_file_label(label)
        if folded is None:
            continue
        out[_code_text(num)] = folded
    return out


def _check_column_metadata(
    read_columns: list[str],
    *,
    meta: Any,
    entries: Mapping[str, Mapping[str, Any]],
    treatment_sources: set[str],
    filename: str,
) -> tuple[dict[str, bool], dict[str, _DeclaredMissing]]:
    readstat_types = getattr(meta, "readstat_variable_types", None) or {}
    original_types = getattr(meta, "original_variable_types", None) or {}
    missing_ranges_map = getattr(meta, "missing_ranges", None) or {}

    is_text_col: dict[str, bool] = {}
    declared_by_col: dict[str, _DeclaredMissing] = {}

    for column in read_columns:
        is_text = readstat_types.get(column) == "string"
        is_text_col[column] = is_text
        declared = _DeclaredMissing.from_meta(
            missing_ranges_map.get(column), is_text=is_text
        )
        declared_by_col[column] = declared

        # 7.1 A date or time
        fmt = original_types.get(column)
        if isinstance(fmt, str):
            match = re.match(r"[A-Za-z]+", fmt)
            if match and match.group(0).upper() in DATE_FORMATS:
                raise SpssExtractionStop(
                    f"{column} is a date or time in {filename} (format {fmt}); "
                    "this version does not extract dates."
                )

        # 7.2 A registry code's kind
        entry = entries.get(column) or {}
        codebook = (
            entry.get("codebook")
            if isinstance(entry.get("codebook"), Mapping)
            else {}
        )
        for field_name in ("missing_codes", "value_codes"):
            if field_name in codebook and not isinstance(
                codebook[field_name], list
            ):
                raise SpssExtractionStop(
                    f"The registry's codebook.{field_name} of {column} "
                    "is not a list of codes."
                )
        reg_missing_codes = codebook.get("missing_codes") or []
        reg_value_codes = codebook.get("value_codes") or []

        for code_kind, codes in (
            ("missing", reg_missing_codes),
            ("value", reg_value_codes),
        ):
            for item in codes:
                if _is_registry_number(item):
                    if is_text:
                        raise SpssExtractionStop(
                            f"The registry lists {_format_code(item)} as a "
                            f"{code_kind} code of {column}, whose values in "
                            f"{filename} are text."
                        )
                elif isinstance(item, str):
                    if not is_text:
                        raise SpssExtractionStop(
                            f"The registry lists {_format_code(item)} as a "
                            f"{code_kind} code of {column}, whose values in "
                            f"{filename} are numbers."
                        )
                elif isinstance(item, bool):
                    raise SpssExtractionStop(
                        f"The registry lists {item!r} as a {code_kind} code "
                        f"of {column}: YAML reads an unquoted yes, no, on or "
                        "off as true or false, so write that code in quotes."
                    )
                else:
                    raise SpssExtractionStop(
                        f"The registry lists {item!r} as a {code_kind} code "
                        f"of {column}, which is neither a number nor text."
                    )

        if reg_missing_codes and reg_value_codes:
            missing_keys = {
                ("num", float(item))
                if _is_registry_number(item)
                else ("str", item.rstrip())
                for item in reg_missing_codes
            }
            for item in reg_value_codes:
                key = (
                    ("num", float(item))
                    if _is_registry_number(item)
                    else ("str", item.rstrip())
                )
                if key in missing_keys:
                    raise SpssExtractionStop(
                        f"The registry lists {_format_code(key[1])} as both "
                        f"a missing code and a value code of {column}."
                    )

        # 7.3 A value code the file declares as missing
        for item in reg_value_codes:
            if declared.matches_value(item, is_text=is_text):
                raise SpssExtractionStop(
                    f"The registry lists {_format_code(item)} as a value code "
                    f"of {column}, but {filename} declares it as missing."
                )

        # 7.4 A treatment that is text
        if column in treatment_sources and is_text:
            raise SpssExtractionStop(
                f"{column}, the treatment, is text in {filename}; "
                "this version counts a treatment only from numbers."
            )

    return is_text_col, declared_by_col


def _apply_subset(
    frame: pd.DataFrame,
    subset_var: str,
    subset_value: Any,
    *,
    is_text: bool,
    keep_column: bool,
    filename: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows_in_file = int(len(frame))
    value_display = (
        subset_value
        if isinstance(subset_value, str)
        else str(_code(subset_value))
    )

    if is_text:
        target_text = (
            subset_value.rstrip()
            if isinstance(subset_value, str)
            else str(_code(subset_value)).rstrip()
        )
        col_series = frame[subset_var]
        non_null = col_series.notna()
        stripped = col_series.str.rstrip() if non_null.any() else col_series
        keep_mask = (
            non_null & (stripped == target_text).fillna(False)
        ).astype(bool)
    else:
        target_num: Optional[float] = None
        if not isinstance(subset_value, bool):
            try:
                cand = float(subset_value)
                if not math.isnan(cand):
                    target_num = cand
            except (TypeError, ValueError):
                target_num = None
        if target_num is None:
            keep_mask = pd.Series(False, index=frame.index, dtype=bool)
        else:
            col_nums = pd.to_numeric(frame[subset_var], errors="coerce")
            keep_mask = (col_nums == target_num).fillna(False).astype(bool)

    if not bool(keep_mask.any()):
        raise SpssExtractionStop(
            f"The subset {subset_var} = {value_display} holds no row of {filename}."
        )

    subset_frame = frame.loc[keep_mask].reset_index(drop=True)
    rows_in_subset = int(len(subset_frame))
    if not keep_column:
        subset_frame = subset_frame.drop(columns=[subset_var])

    record = {
        "variable": subset_var,
        "value": subset_value,
        "rows_in_file": rows_in_file,
        "rows_in_subset": rows_in_subset,
    }
    return subset_frame, record


def _is_like_missing_label(label: Any) -> bool:
    if not label:
        return False
    upper = str(label).upper()
    return any(phrase in upper for phrase in LIKE_MISSING_PHRASES)


def _role_stop_columns(
    role_variables: Mapping[str, str],
    followed: Mapping[str, Mapping[str, Any]],
) -> set[str]:
    """Role columns and every source column of a derived role variable."""
    # Phase 1j batch 55b, class B: undeclared like-missing codes must stop on
    # a derived role variable's source columns just as on a direct role column.
    columns = set(role_variables)
    for name in role_variables:
        declaration = followed.get(name)
        if declaration is None:
            continue
        for source in declaration.get("source_columns") or []:
            if isinstance(source, str) and source.strip():
                columns.add(source.strip())
    return columns


def _mask_and_count_columns(
    frame: pd.DataFrame,
    *,
    entries: Mapping[str, Mapping[str, Any]],
    declared_by_col: Mapping[str, _DeclaredMissing],
    is_text_col: Mapping[str, bool],
    value_labels_map: Mapping[str, Mapping[Any, Any]],
    role_stop_columns: set[str],
    filename: str,
) -> tuple[
    dict[str, dict[str, int]],
    dict[str, pd.Series],
    dict[str, dict[str, Optional[str]]],
    dict[str, dict[str, Optional[str]]],
    dict[str, dict[str, int]],
]:
    reserved_cells: dict[str, dict[str, int]] = {}
    raw_codes: dict[str, pd.Series] = {}
    registry_codes: dict[str, dict[str, Optional[str]]] = {}
    value_codes: dict[str, dict[str, Optional[str]]] = {}
    undeclared_like_missing: dict[str, dict[str, int]] = {}

    for col in sorted(frame.columns):
        is_text = bool(is_text_col.get(col))
        declared = declared_by_col.get(col) or _DeclaredMissing()
        entry = entries.get(col) or {}
        codebook = (
            entry.get("codebook")
            if isinstance(entry.get("codebook"), Mapping)
            else {}
        )
        reg_missing_list = list(codebook.get("missing_codes") or [])
        reg_value_list = list(codebook.get("value_codes") or [])
        var_labels = value_labels_map.get(col) or {}

        if is_text:
            series = frame[col]
            non_null = series.notna()
            stripped = series.str.rstrip() if non_null.any() else series

            str_label_lookup: dict[str, Optional[str]] = {}
            for lbl_code, lbl_text in var_labels.items():
                if isinstance(lbl_code, str):
                    str_label_lookup[lbl_code.rstrip()] = (
                        None if lbl_text is None else str(lbl_text)
                    )

            reg_miss_strs = [
                c.rstrip() for c in reg_missing_list if isinstance(c, str)
            ]
            reg_val_strs = [
                c.rstrip() for c in reg_value_list if isinstance(c, str)
            ]
            reg_miss_set = set(reg_miss_strs)
            reg_val_set = set(reg_val_strs)

            if reg_miss_strs:
                registry_codes[col] = {
                    code: str_label_lookup.get(code) for code in reg_miss_strs
                }
            if reg_val_strs:
                value_codes[col] = {
                    code: str_label_lookup.get(code) for code in reg_val_strs
                }

            undeclared_counts: dict[str, int] = {}
            undeclared_info: dict[str, tuple[int, str, str]] = {}
            for lbl_code, lbl_text in var_labels.items():
                if not isinstance(lbl_code, str):
                    continue
                if not _is_like_missing_label(lbl_text):
                    continue
                code_str = lbl_code.rstrip()
                if code_str == "":
                    continue
                if code_str in undeclared_info:
                    continue
                if declared.matches_value(code_str, is_text=True):
                    continue
                if code_str in reg_miss_set or code_str in reg_val_set:
                    continue
                n = int((non_null & (stripped == code_str).fillna(False)).sum())
                if n > 0:
                    undeclared_counts[code_str] = n
                    undeclared_info[code_str] = (n, code_str, str(lbl_text))

            if undeclared_counts:
                sorted_undeclared = dict(sorted(undeclared_counts.items()))
                undeclared_like_missing[col] = sorted_undeclared
                if col in role_stop_columns:
                    first_key = next(iter(sorted_undeclared))
                    n, raw_code, label = undeclared_info[first_key]
                    raise SpssExtractionStop(
                        f"{col} holds {n} cells at {_format_code(raw_code)} "
                        f"('{label}'), which {filename} does not declare as "
                        "missing and the registry does not list. List it in "
                        "the registry's missing_codes, or in its value_codes "
                        "if it is a value."
                    )

            declared_mask = declared.mask_text(stripped, non_null)
            reg_miss_mask = (
                (non_null & stripped.isin(reg_miss_set).fillna(False)).astype(bool)
                if reg_miss_set
                else pd.Series(False, index=frame.index, dtype=bool)
            )
            empty_text_mask = (
                non_null & (stripped == "").fillna(False)
            ).astype(bool)
            val_mask = (
                (non_null & stripped.isin(reg_val_set).fillna(False)).astype(bool)
                if reg_val_set
                else pd.Series(False, index=frame.index, dtype=bool)
            )
            mask = (declared_mask | reg_miss_mask | empty_text_mask) & ~val_mask

            countable_mask = mask & ~empty_text_mask
            if bool(countable_mask.any()):
                counted = {
                    str(code): int(n)
                    for code, n in stripped[countable_mask]
                    .value_counts()
                    .sort_index()
                    .items()
                }
                if counted:
                    reserved_cells[col] = counted

            cleaned = series.where(~mask)
            if cleaned.notna().any():
                cleaned = cleaned.str.rstrip()
            frame[col] = cleaned
        else:
            numbers = pd.to_numeric(frame[col], errors="coerce").astype("float64")

            num_label_lookup: dict[float, Optional[str]] = {}
            for lbl_code, lbl_text in var_labels.items():
                if isinstance(lbl_code, bool):
                    continue
                try:
                    num_key = float(lbl_code)
                except (TypeError, ValueError):
                    continue
                if not math.isnan(num_key):
                    num_label_lookup[num_key] = (
                        None if lbl_text is None else str(lbl_text)
                    )

            reg_miss_nums = [
                float(c) for c in reg_missing_list if _is_registry_number(c)
            ]
            reg_val_nums = [
                float(c) for c in reg_value_list if _is_registry_number(c)
            ]
            reg_miss_set = set(reg_miss_nums)
            reg_val_set = set(reg_val_nums)

            if reg_miss_nums:
                registry_codes[col] = {
                    _code_text(code): num_label_lookup.get(code)
                    for code in reg_miss_nums
                }
            if reg_val_nums:
                value_codes[col] = {
                    _code_text(code): num_label_lookup.get(code)
                    for code in reg_val_nums
                }

            undeclared_counts = {}
            undeclared_info_num: dict[str, tuple[int, float, str]] = {}
            for lbl_code, lbl_text in var_labels.items():
                if isinstance(lbl_code, bool):
                    continue
                try:
                    code_num = float(lbl_code)
                except (TypeError, ValueError):
                    continue
                if math.isnan(code_num):
                    continue
                if not _is_like_missing_label(lbl_text):
                    continue
                key = _code_text(code_num)
                if key in undeclared_info_num:
                    continue
                if declared.matches_value(code_num, is_text=False):
                    continue
                if code_num in reg_miss_set or code_num in reg_val_set:
                    continue
                n = int((numbers == code_num).fillna(False).sum())
                if n > 0:
                    undeclared_counts[key] = n
                    undeclared_info_num[key] = (n, code_num, str(lbl_text))

            if undeclared_counts:
                sorted_undeclared = dict(sorted(undeclared_counts.items()))
                undeclared_like_missing[col] = sorted_undeclared
                if col in role_stop_columns:
                    first_key = next(iter(sorted_undeclared))
                    n, raw_code_num, label = undeclared_info_num[first_key]
                    raise SpssExtractionStop(
                        f"{col} holds {n} cells at {_format_code(raw_code_num)} "
                        f"('{label}'), which {filename} does not declare as "
                        "missing and the registry does not list. List it in "
                        "the registry's missing_codes, or in its value_codes "
                        "if it is a value."
                    )

            declared_mask = declared.mask_numeric(numbers)
            reg_miss_mask = (
                numbers.isin(reg_miss_nums).fillna(False).astype(bool)
                if reg_miss_nums
                else pd.Series(False, index=frame.index, dtype=bool)
            )
            val_mask = (
                numbers.isin(reg_val_nums).fillna(False).astype(bool)
                if reg_val_nums
                else pd.Series(False, index=frame.index, dtype=bool)
            )
            mask = (declared_mask | reg_miss_mask) & ~val_mask

            if bool(mask.any()):
                counted = {
                    _code_text(float(code)): int(n)
                    for code, n in numbers[mask]
                    .value_counts()
                    .sort_index()
                    .items()
                }
                if counted:
                    reserved_cells[col] = counted
                raw_codes[col] = numbers.where(mask)

            frame[col] = numbers.where(~mask)

    return (
        reserved_cells,
        raw_codes,
        registry_codes,
        value_codes,
        undeclared_like_missing,
    )


def _extract_spss_input(
    *,
    dataset_name: str,
    raw_path: str,
    kind: str,
    spec: dict[str, Any],
    registry: dict[str, Any],
    output_dir: str,
    adapter: DatasetAdapter,
    run_registry: Optional[Mapping[str, Any]] = None,
) -> ExtractionResult:
    import pyreadstat

    filename = os.path.basename(raw_path)

    # 1. The metadata.
    try:
        _, meta = pyreadstat.read_sav(
            raw_path,
            metadataonly=True,
            user_missing=True,
        )
    except Exception as exc:
        raise SpssExtractionStop(
            f"{filename} could not be read ({type(exc).__name__})."
        ) from exc
    header = list(meta.column_names)

    # 2. The row count.
    if meta.number_rows is None:
        raise SpssExtractionStop(
            f"{filename} does not say how many rows it holds, so it is not read."
        )

    # 3. The declarations.
    declarations, problems = resolve_derived_variables(spec, registry, strict=True)
    if problems:
        raise SpssExtractionStop(
            "derived-variable declarations are not usable: " + "; ".join(problems)
        )
    followed = {
        name: decl
        for name, decl in declarations.items()
        if decl.get("declared_by_spec") or decl.get("legacy")
    }

    # 4. The names, checked exactly against header before anything is read.
    subset_var, subset_value = _subset_config(registry)
    names_to_check = _collect_checked_names(
        spec, registry, adapter, followed, subset_var
    )
    _check_names(names_to_check, header, filename)

    # 5. The columns to read.
    wanted = collect_variables(
        spec, registry, adapter, header, derived_variables=declarations
    )
    if not wanted:
        raise SpssExtractionStop(
            "no raw column named by the research spec or registry exists in "
            f"{filename}; header has {len(header)} columns"
        )
    read_columns = sorted(wanted)
    if subset_var is not None and subset_var not in wanted:
        read_columns.append(subset_var)

    # 6. The cap.
    rows = int(meta.number_rows)
    k = len(read_columns)
    cells = rows * k
    cap = CELL_CAP
    if cells > cap:
        raise SpssExtractionStop(
            f"{filename} holds {rows} rows; reading {k} of its columns is "
            f"{cells} cells, above this version's limit of {cap}."
        )

    # 7. Each column of the read list, from the metadata, in read-list order.
    entries = registry_variables(registry)
    treatment_sources = _treatment_source_columns(spec, followed)
    is_text_col, declared_by_col = _check_column_metadata(
        read_columns,
        meta=meta,
        entries=entries,
        treatment_sources=treatment_sources,
        filename=filename,
    )

    # 8. The read.
    try:
        frame, _ = pyreadstat.read_sav(
            raw_path,
            usecols=list(read_columns),
            user_missing=True,
            disable_datetime_conversion=True,
            apply_value_formats=False,
        )
    except Exception as exc:
        raise SpssExtractionStop(
            f"{filename} could not be read ({type(exc).__name__})."
        ) from exc

    # 10. The subset.
    subset_manifest: Optional[dict[str, Any]] = None
    if subset_var is not None:
        frame, subset_manifest = _apply_subset(
            frame,
            subset_var,
            subset_value,
            is_text=is_text_col[subset_var],
            keep_column=subset_var in wanted,
            filename=filename,
        )

    # 11. Masking and counts, on the kept rows, for each column of the frame.
    role_variables = spec_role_variables(spec)
    role_stop_columns = _role_stop_columns(role_variables, followed)
    value_labels_map = getattr(meta, "variable_value_labels", None) or {}
    (
        reserved_cells,
        raw_codes,
        registry_codes,
        value_codes,
        undeclared_like_missing,
    ) = _mask_and_count_columns(
        frame,
        entries=entries,
        declared_by_col=declared_by_col,
        is_text_col=is_text_col,
        value_labels_map=value_labels_map,
        role_stop_columns=role_stop_columns,
        filename=filename,
    )

    # 12. The tail, as the CSV path's, with every error wrapped.
    derived_series: dict[str, pd.Series] = {}
    derived_manifest: dict[str, dict[str, Any]] = {}
    for name, declaration in declarations.items():
        if not declaration.get("declared_by_spec") and not declaration.get("legacy"):
            continue
        try:
            derived_series[name] = apply_derived(name, declaration, frame)
        except (DerivedVariableError, KeyError) as exc:
            if declaration.get("declared_by_spec"):
                raise SpssExtractionStop(
                    f"The derived variable {name} could not be built from "
                    f"{filename}: {type(exc).__name__}: {exc}."
                ) from exc
            continue
        except RecipeError as exc:
            raise SpssExtractionStop(
                f"The derived variable {name} could not be built from "
                f"{filename}: {type(exc).__name__}: {exc}."
            ) from exc
        except Exception as exc:
            raise SpssExtractionStop(
                f"The derived variable {name} could not be built from "
                f"{filename}: {type(exc).__name__}: {exc}."
            ) from exc
        derived_manifest[name] = _declaration_manifest({name: declaration})[name]

    if derived_series:
        frame = pd.concat(
            [frame, pd.DataFrame(derived_series, index=frame.index)], axis=1
        )
    derived = list(derived_series)

    ordered = [name for name in sorted(wanted) if name in frame.columns]
    ordered += [name for name in derived if name not in ordered]
    frame = frame[ordered]

    verification = check_analytic_input_frame(frame, declarations, spec)
    if not verification["ok"]:
        messages = "; ".join(
            str(item.get("message") or "") for item in verification["findings"]
        )
        raise SpssExtractionStop(
            "the analytic input does not hold the spec's variables built from "
            "their declared sources: " + messages
        )

    # 13. The sample size, before any write.
    levels = registry.get("levels")
    if not isinstance(levels, Mapping) or "student" not in levels:
        raise SpssExtractionStop(
            "The registry does not give levels.student."
        )
    expected_rows = levels["student"]
    actual_rows = int(len(frame))
    if actual_rows != expected_rows:
        raise SpssExtractionStop(
            f"The extract holds {actual_rows} rows, and the registry's "
            f"levels.student is {expected_rows}."
        )

    # 14. The write.
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "analytic_input.csv")
    frame.to_csv(csv_path, index=False)

    # 15. The treatment facts.
    try:
        treatment_facts = compute(
            frame,
            spec,
            raw_codes=raw_codes,
            entries=entries,
            derived=derived_manifest,
            # On the SPSS branch, general_labels are the file's own labels of
            # the treatment's source column, folded.
            general_labels=_treatment_value_labels(
                spec, derived_manifest, value_labels_map
            ),
        )
    except Exception as exc:  # noqa: BLE001 - the count failed: say so in the record
        treatment_facts = {
            "schema": "treatment-facts/1",
            "countable": False,
            "why_not": (
                "the host's count raised "
                + type(exc).__name__
                + ": "
                + str(exc)[:200]
            ),
        }

    # 16. The manifest.
    columns: dict[str, dict[str, Any]] = {}
    for name in frame.columns:
        series = frame[name]
        pct_missing = (
            0.0
            if len(series) == 0
            else round(float(series.isna().mean() * 100), 2)
        )
        col_entry: dict[str, Any] = {
            "dtype": str(series.dtype),
            "role": wanted.get(name, "derived" if name in derived else "unknown"),
            "n_missing": int(series.isna().sum()),
            "pct_missing": pct_missing,
            "n_unique": int(series.nunique(dropna=True)),
        }
        own = own_missing_codes(entries.get(name))
        if own:
            col_entry["own_missing_codes"] = [_code_text(code) for code in own]
        declared = declared_by_col.get(name)
        if declared is not None and not declared.is_empty():
            col_entry["declared_missing"] = declared.to_manifest()
        if name in registry_codes:
            col_entry["registry_codes"] = registry_codes[name]
        if name in value_codes:
            col_entry["value_codes"] = value_codes[name]
        if name in reserved_cells:
            col_entry["reserved_code_cells"] = reserved_cells[name]
        if name in undeclared_like_missing:
            col_entry["undeclared_like_missing"] = undeclared_like_missing[name]
        columns[name] = col_entry

    manifest: dict[str, Any] = {
        "dataset": dataset_name,
        "source_path": os.path.abspath(raw_path),
        "source_sha256": _sha256(raw_path),
        "source_kind": kind,
        "source_columns": len(header),
        "n_rows": int(len(frame)),
    }
    if subset_manifest is not None:
        manifest["subset"] = subset_manifest
    manifest["n_columns"] = int(frame.shape[1])
    manifest["columns"] = columns
    manifest["derived_variables"] = _declaration_manifest(declarations)
    manifest["derived"] = derived_manifest
    manifest["spec_variables"] = {
        name: {"role": role, "present": name in frame.columns}
        for name, role in role_variables.items()
    }
    manifest_value_labels, manifest_value_labels_left_out = (
        _manifest_value_labels(frame.columns, role_variables, value_labels_map)
    )
    manifest["brr"] = brr_design_columns(spec, registry, header)
    manifest["missing_rule_declared"] = MISSING_RULE_DECLARED
    manifest["undeclared_like_missing_rule"] = UNDECLARED_LIKE_MISSING_RULE
    manifest["file_value_labels"] = manifest_value_labels
    manifest["file_value_labels_left_out"] = manifest_value_labels_left_out
    manifest["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if run_registry:
        manifest["registry_sha256"] = run_registry.get("sha256")
    if treatment_facts is not None:
        manifest["treatment_facts"] = treatment_facts

    manifest_path = os.path.join(output_dir, "data_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    # 17. Return the ExtractionResult.
    return ExtractionResult(
        path=csv_path,
        manifest_path=manifest_path,
        n_rows=int(len(frame)),
        n_columns=int(frame.shape[1]),
        columns=list(frame.columns),
        derived=derived,
        missing={name: int(frame[name].isna().sum()) for name in frame.columns},
    )


def extract_spss_input(
    *,
    dataset_name: str,
    raw_path: str,
    kind: str,
    spec: dict[str, Any],
    registry: dict[str, Any],
    output_dir: str,
    adapter: DatasetAdapter,
    run_registry: Optional[Mapping[str, Any]] = None,
) -> ExtractionResult:
    """Extract analytic_input.csv and data_manifest.json from a .sav or .zsav file."""
    try:
        return _extract_spss_input(
            dataset_name=dataset_name,
            raw_path=raw_path,
            kind=kind,
            spec=spec,
            registry=registry,
            output_dir=output_dir,
            adapter=adapter,
            run_registry=run_registry,
        )
    except SpssExtractionStop:
        raise
    except Exception as exc:
        filename = os.path.basename(raw_path) if raw_path else str(raw_path)
        raise SpssExtractionStop(
            f"{filename} could not be extracted ({type(exc).__name__}: {exc})."
        ) from exc
