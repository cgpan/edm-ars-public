"""Deterministic data extraction, before any LLM-generated code runs.

Phase 1b lost 11 of 16 ENGINEERING cells to generated code that read a
9,614-column, 2 GB CSV whole (OOM), passed pandas string columns through
float() (NAType), or expected a derived column that no code had written
(KeyError: dropout_derived). None of those is a research decision; all are
infrastructure.

This module loads only the columns the spec and registry name, maps the
dataset's missing-value codes to NA, coerces types, applies the declared
derived-variable recipes (Phase 1g section 7.2), and writes ONE small file:

    analytic_input.csv     typed, missing-coded, one row per student
    data_manifest.json     columns, dtypes, n, missing counts, source hash,
                           the resolved derived-variable declarations

Generated code reads only analytic_input.csv. The raw CSV is never opened by
the LLM's process (I32): the DataEngineer's executor runs without the raw
mount or RAW_DATA_PATH.

collect_variables follows a derived name to its declared source_columns, and
extract_analytic_input refuses to write a silent fallback: an unresolved
declaration or a missing spec variable raises DerivedVariableError, never a
substitution (I30/I31).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator, Mapping, Optional

import pandas as pd

from src.dataset_adapter import DatasetAdapter, create_dataset_adapter
from src.derived_recipes import (
    DerivedVariableError,
    apply_derived,
    check_analytic_input_frame,
    merge_locked_derived_variables,
    registry_variable_entries,
    resolve_derived_variables,
    spec_role_variables,
)
from src.spss_files import spss_kind

#: Labels that mean "no value" in the labeled NCES extracts.
MISSING_LABELS = {
    "Missing",
    "Unit non-response",
    "Data suppressed",
    "Component not applicable",
    "Item legitimate skip/NA",
    "Item not administered",
    "Don't know",
    "Not applicable",
    "Not ascertained",
    "Refused",
}

#: Numeric sentinels for continuous NCES variables. Only the two extreme
#: codes: -1..-4 can be legitimate values on composite scores (ELS byses1).
CONTINUOUS_SENTINELS = {-9.0, -8.0}


@dataclass
class ExtractionResult:
    path: str
    manifest_path: str
    n_rows: int
    n_columns: int
    columns: list[str] = field(default_factory=list)
    derived: list[str] = field(default_factory=list)
    missing: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "manifest_path": self.manifest_path,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "columns": self.columns,
            "derived": self.derived,
            "missing": self.missing,
        }


def _iter_variable_entries(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if isinstance(node.get("name"), str):
            yield node
        else:
            for value in node.values():
                yield from _iter_variable_entries(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_variable_entries(item)


def registry_variables(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return registry_variable_entries(registry)


def raw_header(path: str) -> list[str]:
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        return next(reader)


def _add(target: dict[str, str], name: Any, role: str, header: set[str]) -> None:
    if not isinstance(name, str):
        return
    name = name.strip()
    if name and name in header:
        target.setdefault(name, role)


def _expand_replicate_pattern(pattern: str) -> list[str]:
    """Expand "W1STUDENT{001..200}" to the 200 concrete column names."""
    import re as _re

    match = _re.search(r"\{0*(\d+)\.\.0*(\d+)\}", str(pattern or ""))
    if not match:
        return []
    first, last = int(match.group(1)), int(match.group(2))
    width = len(match.group(2))
    prefix = str(pattern)[: match.start()]
    return [prefix + str(index).zfill(width) for index in range(first, last + 1)]


def brr_design_columns(
    spec: dict[str, Any],
    registry: dict[str, Any],
    header: list[str],
) -> dict[str, Any]:
    """The row key and replicate family to carry into analytic_input (Q30).

    Phase 1f section 6: the public-use extract documents 200 BRR replicate
    weights per family, but the analytic input preserved only the full-sample
    weight and no row key, so a design-based variance was impossible end to end.
    This returns what the extractor must carry: the source row key and the
    replicate family that matches the analysis wave (the spec names it, the
    registry declares the families; the default is the base-year family).
    """
    header_set = {str(name) for name in header}
    design = registry.get("survey_design") or {}
    replicate = design.get("replicate_weights") or {}
    if not replicate.get("available"):
        return {"available": False, "reason": "registry declares no replicate weights"}
    families = replicate.get("families") or {}
    weighting = spec.get("weighting") if isinstance(spec, dict) else None
    requested = ""
    if isinstance(weighting, dict):
        requested = str(weighting.get("replicate_family") or "")
    chosen_key = ""
    if requested:
        for key in families:
            if requested == str(key) or str(key).startswith(requested):
                chosen_key = str(key)
                break
        if not chosen_key:
            for key, block in families.items():
                if requested.lower() in str(key).lower() or requested.lower() in str(
                    (block or {}).get("full_sample_weight") or ""
                ).lower():
                    chosen_key = str(key)
                    break
    if not chosen_key and "base_year_student" in families:
        chosen_key = "base_year_student"
    if not chosen_key and families:
        chosen_key = str(next(iter(families)))
    family = families.get(chosen_key) or {}
    replicate_columns = [
        name
        for name in _expand_replicate_pattern(str(family.get("replicate_pattern") or ""))
        if name in header_set
    ]
    row_key_candidates = (
        str(design.get("row_key") or ""),
        str((replicate or {}).get("row_key") or ""),
        "STU_ID",
        "STUDENT_ID",
    )
    row_key = next((name for name in row_key_candidates if name and name in header_set), "")
    return {
        "available": bool(replicate_columns),
        "family": chosen_key,
        "full_sample_weight": family.get("full_sample_weight"),
        "row_key": row_key,
        "replicate_columns": replicate_columns,
        "requested_by_spec": requested or None,
        "defaulted": not bool(requested),
    }


def collect_variables(
    spec: dict[str, Any],
    registry: dict[str, Any],
    adapter: DatasetAdapter,
    header: list[str],
    derived_variables: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> dict[str, str]:
    """variable -> role. Only raw names that exist in the header are kept.

    A derived variable named by the spec (treatment, outcome, grouping, or an
    explicit derived_variables declaration) is followed to its declared
    source_columns -- never silently dropped, and never substituted by another
    raw column (I30).
    """
    header_set = set(header)
    wanted: dict[str, str] = {}

    # 1) every string in the spec that is a raw column
    def walk(node: Any, key: str = "") -> None:
        if isinstance(node, dict):
            for child_key, value in node.items():
                walk(value, str(child_key))
        elif isinstance(node, list):
            for item in node:
                walk(item, key)
        elif isinstance(node, str):
            _add(wanted, node, key or "spec", header_set)

    walk(spec)

    # 2) role-specific keys that may hold a dict (treatment: {variable: ...})
    for role, key in (
        ("outcome", "outcome_variable"),
        ("outcome", "outcome"),
        ("treatment", "treatment"),
        ("group", "group_variable"),
        ("cluster", "cluster_variable"),
        ("weight", "weight_variable"),
    ):
        value = (spec or {}).get(key)
        if isinstance(value, dict):
            _add(wanted, value.get("variable"), role, header_set)
        else:
            _add(wanted, value, role, header_set)

    # 3) registry: the dataset's own cluster variables / reconstruction
    design = registry.get("survey_design") or {}
    cluster = design.get("cluster") or {}
    _add(wanted, cluster.get("id_variable"), "cluster", header_set)
    for name in cluster.get("reconstructed_from") or []:
        _add(wanted, name, "cluster_reconstruction", header_set)
    for role in ("weights", "strata", "psu"):
        block = design.get(role) or {}
        for name in block.get("variables") or []:
            _add(wanted, name, role, header_set)
        _add(wanted, block.get("id_variable"), role, header_set)

    # 4) protected attributes always, so subgroup analysis cannot fail on a
    #    column the extractor did not carry.
    for name in adapter.get_protected_attributes():
        _add(wanted, name, "protected", header_set)

    # 5b) Phase 1f Q30: the source row key and the replicate family that
    #     matches the analysis wave, so a BRR variance is estimable end to end.
    brr = brr_design_columns(spec, registry, header)
    if brr.get("available"):
        _add(wanted, brr.get("row_key"), "design_row_key", header_set)
        for name in brr.get("replicate_columns") or []:
            _add(wanted, name, "design_replicate", header_set)

    # 5c) Phase 1g section 7.2: follow every derived name to its declared
    #     source columns. The derived output name itself is never a raw column.
    if derived_variables is None:
        derived_variables, _problems = resolve_derived_variables(spec, registry)
    declarations = dict(derived_variables or {})
    for name, declaration in declarations.items():
        declared_by_spec = bool(declaration.get("declared_by_spec"))
        is_legacy = bool(declaration.get("legacy"))
        # Legacy registry recipes keep the Phase 1b behaviour (their source is
        # always carried); new schema recipes are carried when the spec needs
        # them, not for every run of the dataset.
        if not declared_by_spec and not is_legacy:
            continue
        wanted.pop(name, None)
        for source in declaration.get("source_columns") or []:
            _add(wanted, source, "derived_source", header_set)
            # A source named only inside derived_variables is walked under the
            # child key "source_columns"; the extractor's role is the clearer
            # one. A source that is also a predictor/adjustment keeps that role.
            if source in header_set and wanted.get(source) in (
                None,
                "source_columns",
                "derived_source",
                "spec",
            ):
                wanted[source] = "derived_source"

    return wanted


def registry_range(entry: Mapping[str, Any] | None) -> tuple[float, float] | None:
    """The two-number range a continuous variable's registry entry gives, or None."""
    if str((entry or {}).get("type") or "").lower() != "continuous":
        return None
    rng = (entry or {}).get("range")
    if (
        isinstance(rng, (list, tuple))
        and len(rng) == 2
        and all(isinstance(end, (int, float)) and not isinstance(end, bool) for end in rng)
    ):
        return float(rng[0]), float(rng[1])
    return None


def reserved_below(entry: Mapping[str, Any] | None) -> float | None:
    """The lower end of a continuous variable's registry range, or None.

    Phase 1j batch 30. CONTINUOUS_SENTINELS is the same for every numeric
    variable and holds only -8 and -9, because -1 to -4 are real values of
    some composite scores. A reserved code that is neither was therefore
    left in the extract as a number: -7 ("Item legitimate skip/NA": by the
    codebook the scale is set to -7 for a student who was not taking a fall
    mathematics class) in X1MTHEFF, for 2,113 students, read by later code
    as the scale value -7.

    The registry gives every continuous variable its range of real values
    (51 of 51 in HSLS:09, 11 of 11 in ELS:2002). In HSLS:09 each lower end
    is the smallest real value in the public-use file; in ELS:2002 each but
    BYMATHSE's, which is rounded to two places. A WHOLE NEGATIVE number
    BELOW that range is a reserved code and is read as no value: on the two
    files that is -9, -8, -7, -6, -4 and -1 and nothing else. A number
    inside the range is a value whatever it is (-1.00 on a standardised
    scale; -4.00 on the school belonging scale, whose range starts at
    -4.35). A number below the range that is not whole stays a value too:
    a range end rounded to two places leaves a few real values just outside
    it (422 in ELS:2002's BYMATHSE). No list of codes is applied to every
    variable, and no registry entry is changed for this rule.
    """
    bounds = registry_range(entry)
    return None if bounds is None else bounds[0]


def reserved_mask(numbers: pd.Series, entry: Mapping[str, Any] | None) -> pd.Series:
    """True where a cell of a numeric column holds a reserved code.

    For a variable that is read as a number (the registry's continuous
    variables, and a numeric column the registry does not list): -8 and -9;
    the codes the variable's own registry entry lists (own_missing_codes);
    and, in a continuous variable with a registry range, a whole negative
    number below the range (reserved_below). A categorical or binary
    variable is not read by this rule, also where the file stores it as
    numbers (ELS:2002's BYSEX keeps -4 and -8).
    """
    mask = numbers.isin(sorted(set(CONTINUOUS_SENTINELS) | set(own_missing_codes(entry))))
    low = reserved_below(entry)
    if low is not None:
        mask = mask | ((numbers < low) & (numbers < 0) & (numbers == numbers.round()))
    return mask


def own_missing_codes(entry: Mapping[str, Any] | None) -> list[float]:
    """The reserved codes the registry's codebook block lists for ONE variable.

    Read where an entry has such a block (three HSLS:09 entries have one).
    Nothing is taken from any list but the variable's own.
    """
    codebook = (entry or {}).get("codebook")
    codes = codebook.get("missing_codes") if isinstance(codebook, Mapping) else None
    out: list[float] = []
    for code in codes or []:
        try:
            value = float(code)
        except (TypeError, ValueError):
            continue
        if value not in out:
            out.append(value)
    return sorted(out)


def _coerce(
    series: pd.Series,
    kind: str,
    *,
    adapter: DatasetAdapter,
    entry: dict[str, Any],
) -> pd.Series:
    labels = set(MISSING_LABELS)
    for code, label in (entry.get("codebook_codes") or {}).items():
        if str(label).strip() in MISSING_LABELS:
            labels.add(str(label).strip())
        # A codebook code is not a missing label by itself; only labels are.
    numeric_codes = [
        float(code)
        for code in (entry.get("codebook_codes") or {})
        if isinstance(code, str) and _is_number(code)
        and str((entry.get("codebook_codes") or {})[code]).strip() in MISSING_LABELS
    ]

    if kind == "continuous":
        out = pd.to_numeric(series, errors="coerce")
        out = out.mask(reserved_mask(out, entry))
        return out.astype("float64")
    if kind in ("count", "ordinal"):
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().mean() >= 0.8:
            numeric = numeric.mask(reserved_mask(numeric, entry))
            return numeric.astype("float64")
    text = series.astype("string").str.strip()
    text = text.mask(text.isin(labels))
    # Batch 30: a code the codebook reserves for THIS variable is no value
    # whatever the variable's type (a labelled binary treatment kept such a
    # code as a category of its own). The general sentinels -8 and -9 stay
    # as they were for a text column: only the variable's own list is added.
    own_codes = own_missing_codes(entry)
    if numeric_codes or own_codes:
        as_num = pd.to_numeric(text, errors="coerce")
        text = text.mask(as_num.isin(list(numeric_codes) + list(own_codes)))
    return text


#: The codebook's general words for a dataset's reserved codes, by code, for
#: a count of students by reason (Phase 1j batch 30). They are the value
#: labels the dataset's own codebook prints for the code in every variable
#: that has it. What a code means for ONE variable (why a scale is set to
#: -7 for a student) is that variable's codebook page and is not here. In
#: code and not in a file under data_registry/, so that nothing there
#: changes.
#: hsls09_public: NCES 2015-036, the student-level codebook; for example the
#: page of X1MTHEFF (cached in the workspace at
#: work/external/cache/nces/2015036_student.txt, lines 1590 to 1593;
#: retrieved 2026-11-02 by the cache's own record): "-7 Item legitimate
#: skip/NA", "-8 Unit non-response", "-9 Missing".
RESERVED_CODE_WORDS: dict[str, dict[str, str]] = {
    "hsls09_public": {
        "-7": "item legitimate skip or not applicable",
        "-8": "unit non-response",
        "-9": "missing",
    },
}


def reserved_code_words(dataset_name: str) -> dict[str, str]:
    """The codebook's general words for a dataset's reserved codes, by code.

    A dataset the table does not name gives no words; a reason is then
    given by its code.
    """
    return dict(RESERVED_CODE_WORDS.get(str(dataset_name)) or {})


def _code_text(code: float) -> str:
    """-7.0 as "-7"; a code with a fraction as it is."""
    return str(int(code)) if float(code).is_integer() else str(code)


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _sha256(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _declaration_manifest(
    declarations: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    recorded: dict[str, dict[str, Any]] = {}
    for name, declaration in declarations.items():
        recorded[name] = {
            "name": name,
            "type": declaration.get("type"),
            "source_columns": list(declaration.get("source_columns") or []),
            "recipe": declaration.get("recipe"),
            "label": declaration.get("label") or "",
            "declared_by_spec": bool(declaration.get("declared_by_spec")),
            "legacy": bool(declaration.get("legacy")),
            "validated": True,
        }
    return recorded


def extract_analytic_input(
    *,
    dataset_name: str,
    raw_path: str,
    spec: dict[str, Any],
    registry: dict[str, Any],
    output_dir: str,
    adapter: Optional[DatasetAdapter] = None,
    locked_spec: Optional[dict[str, Any]] = None,
    run_registry: Optional[Mapping[str, Any]] = None,
) -> ExtractionResult:
    """Write analytic_input.csv and data_manifest.json. Returns what was written.

    Raises DerivedVariableError (never falls back) when a declared derived
    variable cannot be built from its declared source, when the spec's recipe
    does not mirror the registry's, or when a spec variable is missing from the
    written extract.

    Phase 1j batch 54a: ``run_registry`` is the run's own registry record
    (``ctx.run_registry``); the manifest names its sha256 as
    ``registry_sha256`` only when the run holds one.

    Phase 1j batch 55b: a .sav or .zsav data file goes to
    src.spss_extraction.extract_spss_input, whose stops are SpssExtractionStop
    (a DerivedVariableError).
    """
    adapter = adapter or create_dataset_adapter(dataset_name)
    spec = merge_locked_derived_variables(spec, locked_spec)
    # Phase 1j batch 55b, class B: an SPSS file (.sav or .zsav) takes its own
    # branch (src/spss_extraction.py); the CSV lines below are unchanged.
    kind = spss_kind(raw_path)
    if kind is not None:
        try:
            from src.spss_extraction import extract_spss_input
        except Exception as exc:
            raise DerivedVariableError(
                f"{os.path.basename(raw_path)} could not be extracted "
                f"({type(exc).__name__}: {exc})."
            ) from exc

        return extract_spss_input(
            dataset_name=dataset_name,
            raw_path=raw_path,
            kind=kind,
            spec=spec,
            registry=registry,
            output_dir=output_dir,
            adapter=adapter,
            run_registry=run_registry,
        )
    header = raw_header(raw_path)
    from src import dataset_texts

    if dataset_texts.is_generated(dataset_name):
        design = (registry or {}).get("survey_design")
        cluster = design.get("cluster") if isinstance(design, Mapping) else None
        if isinstance(cluster, Mapping) and cluster.get("available") is True:
            raw_cid = cluster.get("id_variable")
            cid = raw_cid.strip() if isinstance(raw_cid, str) else ""
            if not cid:
                raise DerivedVariableError(
                    "survey_design.cluster.available is true but id_variable is not declared."
                )
            header_set = set(header)
            if cid not in header_set:
                spelling = next((c for c in header if c.lower() == cid.lower()), None)
                if spelling is not None:
                    raise DerivedVariableError(
                        f"Declared cluster column {cid!r} is spelled {spelling!r} in "
                        f"{os.path.basename(raw_path)}."
                    )
                raise DerivedVariableError(
                    f"Declared cluster column {cid!r} is not in "
                    f"{os.path.basename(raw_path)}."
                )
    declarations, problems = resolve_derived_variables(spec, registry, strict=True)
    if problems:
        raise DerivedVariableError(
            "derived-variable declarations are not usable: " + "; ".join(problems)
        )
    wanted = collect_variables(
        spec, registry, adapter, header, derived_variables=declarations
    )
    if not wanted:
        raise DerivedVariableError(
            "no raw column named by the research spec or registry exists in "
            f"{os.path.basename(raw_path)}; header has {len(header)} columns"
        )
    entries = registry_variables(registry)

    frame = pd.read_csv(
        raw_path,
        usecols=sorted(wanted),
        low_memory=False,
    )
    reserved_cells: dict[str, dict[str, int]] = {}
    # Batch 30: for a numeric column, which reserved code each emptied cell
    # held (no value elsewhere). The count of who has no treatment value gives
    # each reason apart from it (src.treatment_facts).
    raw_codes: dict[str, pd.Series] = {}
    for name in sorted(frame.columns):
        entry = entries.get(name) or {}
        kind = str(entry.get("type") or "").lower()
        if not kind:
            kind = (
                "continuous"
                if pd.api.types.is_numeric_dtype(frame[name])
                else "categorical"
            )
        # Count, before they are masked, the cells that hold each numeric
        # reserved code of this variable: the manifest says how many students
        # were at which code, so that a later count of "no value" can give
        # each code apart.
        as_number = pd.to_numeric(frame[name], errors="coerce")
        at_code = reserved_mask(as_number, entry)
        counted = {
            _code_text(code): int(n)
            for code, n in as_number[at_code].value_counts().sort_index().items()
        }
        frame[name] = _coerce(frame[name], kind, adapter=adapter, entry=entry)
        if counted and kind in ("continuous", "count", "ordinal") and pd.api.types.is_float_dtype(frame[name]):
            reserved_cells[name] = counted
            raw_codes[name] = as_number.where(at_code)

    derived_series: dict[str, pd.Series] = {}
    derived_manifest: dict[str, dict[str, Any]] = {}
    for name, declaration in declarations.items():
        if not declaration.get("declared_by_spec") and not declaration.get("legacy"):
            continue
        try:
            derived_series[name] = apply_derived(name, declaration, frame)
        except DerivedVariableError:
            if declaration.get("declared_by_spec"):
                raise
            # A registry legacy recipe whose source is not in this run's extract
            # (e.g. a spec that never needed dropout_derived) is simply absent.
            continue
        except KeyError as exc:  # legacy apply_recipe source absent
            if declaration.get("declared_by_spec"):
                raise DerivedVariableError(str(exc)) from exc
            continue
        derived_manifest[name] = _declaration_manifest({name: declaration})[name]
    if derived_series:
        # One concat, not frame.insert per column: the latter fragments the
        # frame and raises a PerformanceWarning in the pipeline log.
        frame = pd.concat(
            [frame, pd.DataFrame(derived_series, index=frame.index)], axis=1
        )
    derived = list(derived_series)

    # Stable column order: role order first, then name, with derived last.
    ordered = [name for name in sorted(wanted) if name in frame.columns]
    ordered += [name for name in derived if name not in ordered]
    frame = frame[ordered]

    # I30/I31: the written extract must hold every spec variable and every
    # declared derived column, built from the declared source. Never a silent
    # substitution; raise before any model sees the data.
    verification = check_analytic_input_frame(frame, declarations, spec)
    if not verification["ok"]:
        messages = "; ".join(
            str(item.get("message") or "") for item in verification["findings"]
        )
        raise DerivedVariableError(
            "the analytic input does not hold the spec's variables built from "
            "their declared sources: " + messages
        )

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "analytic_input.csv")
    frame.to_csv(csv_path, index=False)
    manifest_path = os.path.join(output_dir, "data_manifest.json")
    columns = {}
    for name in frame.columns:
        series = frame[name]
        columns[name] = {
            "dtype": str(series.dtype),
            "role": wanted.get(name, "derived" if name in derived else "unknown"),
            "n_missing": int(series.isna().sum()),
            "pct_missing": round(float(series.isna().mean() * 100), 2),
            "n_unique": int(series.nunique(dropna=True)),
        }
        own = own_missing_codes(entries.get(name))
        if own:
            columns[name]["own_missing_codes"] = [_code_text(code) for code in own]
        low = reserved_below(entries.get(name))
        if low is not None and str(series.dtype) == "float64":
            # The range's lower end the rule used for this column: a whole
            # negative number below it was read as no value.
            columns[name]["reserved_below"] = low
        if name in reserved_cells:
            # Cells of the raw column at each reserved code that was set to
            # empty here (they are part of n_missing above).
            columns[name]["reserved_code_cells"] = reserved_cells[name]
    role_variables = spec_role_variables(spec)
    # Batch 30: for a causal run, the host's own count of the students with
    # an outcome and a treatment value, the others by reason, and the arms.
    # The Data Engineer's validation compares the files it writes with it.
    from src.treatment_facts import compute as compute_treatment_facts

    try:
        treatment_facts = compute_treatment_facts(
            frame,
            spec,
            raw_codes=raw_codes,
            entries=entries,
            derived=derived_manifest,
            general_labels=reserved_code_words(dataset_name),
        )
    except Exception as exc:  # noqa: BLE001 - the count failed: say so in the record
        # Not an extraction failure (the extract is written and right): the
        # host has no count, and a causal run stops on that before its data
        # stage's paid call (DataEngineer.run).
        treatment_facts = {
            "schema": "treatment-facts/1",
            "countable": False,
            "why_not": "the host's count raised " + type(exc).__name__ + ": " + str(exc)[:200],
        }
    manifest = {
        "dataset": dataset_name,
        "source_path": os.path.abspath(raw_path),
        "source_sha256": _sha256(raw_path),
        "source_columns": len(header),
        "n_rows": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "columns": columns,
        # Phase 1g: the self-contained declaration record. The DataEngineer's
        # post-extraction check and the finalize page-check reader both work
        # from this artifact (the locked spec is not in research_spec.json).
        "derived_variables": _declaration_manifest(declarations),
        "derived": derived_manifest,
        "spec_variables": {
            name: {"role": role, "present": name in frame.columns}
            for name, role in role_variables.items()
        },
        "brr": brr_design_columns(spec, registry, header),
        "missing_labels": sorted(MISSING_LABELS),
        "missing_sentinels_continuous": sorted(CONTINUOUS_SENTINELS),
        # Batch 30: what else is read as no value in a numeric column.
        "missing_rule_numeric": (
            "in a variable read as a number (continuous by the registry, or not listed "
            "and numeric): -8 and -9; the codes the variable's own registry entry lists "
            "(own_missing_codes); in a continuous variable with a registry range, a "
            "whole negative number below the range (reserved_below)"
        ),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if run_registry:
        manifest["registry_sha256"] = run_registry.get("sha256")
    if treatment_facts is not None:
        manifest["treatment_facts"] = treatment_facts
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return ExtractionResult(
        path=csv_path,
        manifest_path=manifest_path,
        n_rows=int(len(frame)),
        n_columns=int(frame.shape[1]),
        columns=list(frame.columns),
        derived=derived,
        missing={name: int(frame[name].isna().sum()) for name in frame.columns},
    )
