"""Certified recipes for declared derived variables (I30/I31/I33).

Two engines live here, deliberately:

1. the legacy recipe table (RECIPES / apply_recipe) for the Phase 1b
   dropout_derived variable -- hand-written code, kept for every spec that
   already names it;
2. the schema engine (resolve_derived_variables / apply_derived) for the
   Phase 1g derived-variable contract in
   work/phase1g_derived_variable_schema.md: a locked spec (or the dataset
   registry) declares derived_variables; each entry names its source_columns
   and a tiny recipe object of kind threshold or recode. There is no
   expression evaluator and no arbitrary code.

The extractor (src/data_extraction.py) resolves only the derived recipes the
run's own spec uses (Phase 1i I18: resolving the whole registry leaked HO-3's
derived variables into every dev DataEngineer prompt), then builds every
declared derived column before any model sees the data. collect_variables follows a derived name to its
declared sources. check_analytic_input recomputes each declared column from its
source and compares it with the delivered column; a difference -- or a
delivered column whose source is absent, i.e. a column built from something
else -- is the fail-closed fact spec_variable_substituted (blocks from the
start, stops at ENGINEERING).

collect_findings is the finalize page-check producer adapter (same signature as
the other Phase 1g producers) so the released analytic input can be re-verified
from the artifact alone.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Iterable, Iterator, Mapping, Optional

import pandas as pd

#: Schema version understood by this module. A frozen recipe never changes
#: meaning; a change bumps the version and the specs that carry it.
SCHEMA_VERSION = 1
RECIPE_KINDS = ("threshold", "recode")
DECLARED_TYPES = ("binary", "categorical", "continuous")
FACT_CODE = "spec_variable_substituted"
THRESHOLD_OPERATORS: dict[str, Any] = {
    "gt": lambda series, value: series > value,
    "ge": lambda series, value: series >= value,
    "lt": lambda series, value: series < value,
    "le": lambda series, value: series <= value,
    "eq": lambda series, value: series == value,
    "ne": lambda series, value: series != value,
}

_MISSING = object()


class RecipeError(ValueError):
    """A declared recipe cannot be applied to the observed values."""


class DerivedVariableError(ValueError):
    """A declared derived variable cannot be built from its declared source.

    I30: this is a failure to report, never a reason to fall back to another
    variable or to the raw CSV.
    """


class SpecVariableSubstitutedError(RuntimeError):
    """The analytic input does not reproduce a declared derived column.

    Raised after the deterministic extraction by the DataEngineer. The run
    stops at ENGINEERING; spec_variable_substituted blocks from the start.
    """

    def __init__(self, message: str, findings: Optional[list[dict]] = None):
        super().__init__(message)
        self.findings = findings or []


# ---------------------------------------------------------------------------
# Legacy recipes (Phase 1b): hand-written code, one entry per variable.
# ---------------------------------------------------------------------------
RECIPES: dict[str, dict[str, Any]] = {
    "dropout_from_hscompstat": {
        "source": "X4HSCOMPSTAT",
        "labels": {
            "No HS credential": 1.0,
            "Diploma": 0.0,
            "GED, other HS equivalency, or certificate of attendance": 0.0,
            "Unit non-response": None,
            "Missing": None,
        },
        "codes": {
            "1": 0.0,
            "2": 0.0,
            "3": 1.0,
            "-8": None,
            "-9": None,
        },
        "description": (
            "High-school non-completion: No HS credential -> 1; diploma or "
            "equivalency -> 0; non-response/missing -> NA."
        ),
    },
}


def _map_value(
    value: Any, labels: dict[str, float | None], codes: dict[str, float | None]
) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    if text in labels:
        mapped = labels[text]
        return float("nan") if mapped is None else float(mapped)
    if text in codes:
        mapped = codes[text]
        return float("nan") if mapped is None else float(mapped)
    if text.endswith(".0"):
        text = text[:-2]
        if text in codes:
            mapped = codes[text]
            return float("nan") if mapped is None else float(mapped)
    return float("nan")


def apply_recipe(
    recipe_key: str, frame: pd.DataFrame, entry: dict[str, Any] | None = None
) -> pd.Series:
    """Apply one legacy certified recipe. Kept byte-compatible (Phase 1b)."""
    recipe = RECIPES[recipe_key]
    source = recipe["source"]
    if source not in frame.columns:
        raise KeyError(f"derived recipe {recipe_key!r} needs source {source!r}")
    labels = dict(recipe.get("labels") or {})
    codes = dict(recipe.get("codes") or {})
    return frame[source].map(
        lambda value: _map_value(value, labels, codes)
    ).astype("float64")


# ---------------------------------------------------------------------------
# Schema recipes (Phase 1g section 7.2)
# ---------------------------------------------------------------------------
def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _to_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _text(value: Any) -> str:
    return str(value).strip()


def _sentinel_mask(series: pd.Series, sentinels: Iterable[Any]) -> pd.Series:
    """True where the value is one of the declared sentinels (labels or codes)."""
    mask = pd.Series(False, index=series.index, dtype=bool)
    sentinels = list(sentinels or [])
    if not sentinels:
        return mask
    text = series.map(lambda value: "" if pd.isna(value) else _text(value))
    numeric = pd.to_numeric(series, errors="coerce")
    stripped = text.str.replace(r"\.0$", "", regex=True)
    for sentinel in sentinels:
        if sentinel is None:
            continue
        label = _text(sentinel)
        if label:
            mask = mask | text.eq(label).fillna(False)
            mask = mask | stripped.eq(label).fillna(False)
        number = _to_float(sentinel)
        if number is not None:
            mask = mask | numeric.eq(number).fillna(False)
    return mask


def validate_recipe(name: str, recipe: Any) -> list[str]:
    """Return the reasons a recipe object is not usable (empty when valid)."""
    problems: list[str] = []
    if not isinstance(recipe, dict):
        return [f"derived variable {name!r}: recipe must be an object"]
    version = recipe.get("version")
    if version != SCHEMA_VERSION:
        problems.append(
            f"derived variable {name!r}: recipe.version must be {SCHEMA_VERSION}, "
            f"got {version!r}"
        )
    kind = str(recipe.get("kind") or "")
    if kind not in RECIPE_KINDS:
        problems.append(
            f"derived variable {name!r}: recipe.kind must be one of "
            f"{list(RECIPE_KINDS)}, got {kind!r}"
        )
    if not isinstance(recipe.get("sentinels", []), list):
        problems.append(f"derived variable {name!r}: recipe.sentinels must be a list")
    labels = recipe.get("output_labels")
    if not isinstance(labels, dict) or not labels:
        problems.append(
            f"derived variable {name!r}: recipe.output_labels must be a non-empty mapping"
        )
    if not str(recipe.get("missing_rule") or "").strip():
        problems.append(f"derived variable {name!r}: recipe.missing_rule is required")
    if kind == "threshold":
        operator = str(recipe.get("operator") or "")
        if operator not in THRESHOLD_OPERATORS:
            problems.append(
                f"derived variable {name!r}: recipe.operator must be one of "
                f"{sorted(THRESHOLD_OPERATORS)}, got {operator!r}"
            )
        if not _is_number(recipe.get("value")):
            problems.append(
                f"derived variable {name!r}: recipe.value must be numeric, "
                f"got {recipe.get('value')!r}"
            )
    elif kind == "recode":
        input_values = recipe.get("input_values")
        if not isinstance(input_values, dict) or not input_values:
            problems.append(
                f"derived variable {name!r}: recipe.input_values must be a "
                "non-empty mapping"
            )
        elif isinstance(labels, dict):
            covered = {str(value) for value in input_values.values()}
            unknown_outputs = sorted(covered - {str(key) for key in labels})
            if unknown_outputs:
                problems.append(
                    f"derived variable {name!r}: input_values outputs "
                    f"{unknown_outputs} have no output_labels entry"
                )
    return problems


def apply_recipe_object(
    name: str,
    recipe: Mapping[str, Any],
    series: pd.Series,
    *,
    dtype: str = "binary",
) -> pd.Series:
    """Apply one schema recipe to a source series; returns the derived series.

    Missing (NA / sentinel) stays NA, never 0 (I30). A recode that meets an
    undeclared observed value raises RecipeError and prints the observed label
    set -- the I33 hard-error rule; it never silently becomes all-NA.
    """
    recipe = dict(recipe or {})
    problems = validate_recipe(name, recipe)
    if problems:
        raise RecipeError("; ".join(problems))
    sentinel = _sentinel_mask(series, recipe.get("sentinels") or [])
    kind = str(recipe.get("kind"))

    if kind == "threshold":
        numeric = pd.to_numeric(series, errors="coerce")
        numeric = numeric.mask(sentinel)
        keep = numeric.notna()
        compared = THRESHOLD_OPERATORS[str(recipe["operator"])](
            numeric, float(recipe["value"])
        )
        out = pd.Series(float("nan"), index=series.index, dtype="float64")
        out = out.mask(keep, compared.astype("float64"))
        return out

    # recode: numeric-or-label source -> declared output value.
    input_values = dict(recipe.get("input_values") or {})
    string_map: dict[str, Any] = {}
    numeric_map: dict[float, Any] = {}
    for raw_key, raw_out in input_values.items():
        key = _text(raw_key)
        string_map[key] = raw_out
        number = _to_float(raw_key)
        if number is not None:
            numeric_map[number] = raw_out
    numeric_output = all(
        value is None or _is_number(value) for value in input_values.values()
    )
    out_numeric = pd.Series(float("nan"), index=series.index, dtype="float64")
    out_object = pd.Series([None] * len(series), index=series.index, dtype="object")
    unknown: dict[str, int] = {}
    observed: dict[str, int] = {}
    for position, value in enumerate(series):
        if pd.isna(value) or bool(sentinel.iloc[position]):
            continue
        text = _text(value)
        observed[text] = observed.get(text, 0) + 1
        result = string_map.get(text, _MISSING)
        if result is _MISSING:
            number = _to_float(text)
            if number is not None and number in numeric_map:
                result = numeric_map[number]
        if result is _MISSING:
            unknown[text] = observed[text]
            continue
        if numeric_output:
            out_numeric.iloc[position] = float(result)
        else:
            out_object.iloc[position] = result
    if unknown:
        raise RecipeError(
            f"derived variable {name!r}: recode has no mapping for observed "
            f"value(s) {sorted(unknown)}; input_values covers "
            f"{sorted(string_map)}. Observed label set: "
            + json.dumps(observed, ensure_ascii=False, sort_keys=True)
        )
    if numeric_output:
        return out_numeric
    return out_object


# ---------------------------------------------------------------------------
# Declarations: registry + locked spec
# ---------------------------------------------------------------------------
def _iter_variable_entries(node: Any) -> Iterator[dict[str, Any]]:
    """Same walk as data_extraction: registry variables live in nested maps."""
    if isinstance(node, dict):
        if isinstance(node.get("name"), str):
            yield node
        else:
            for value in node.values():
                yield from _iter_variable_entries(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_variable_entries(item)


def registry_variable_entries(registry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        entry["name"]: entry
        for entry in _iter_variable_entries(registry.get("variables") or {})
    }


def _normalise_recipe(recipe: Any) -> dict[str, Any]:
    if not isinstance(recipe, dict):
        return {}
    # JSON round-trip so a YAML-loaded registry object and a JSON-loaded spec
    # object compare equal.
    return json.loads(json.dumps(recipe, default=str))


def _normalise_declaration(
    name: str,
    raw: Mapping[str, Any],
    *,
    origin: str,
    legacy: bool = False,
) -> dict[str, Any]:
    raw = dict(raw or {})
    source_columns = raw.get("source_columns")
    if isinstance(source_columns, str):
        source_columns = [source_columns]
    if not isinstance(source_columns, list):
        source_columns = []
    declaration: dict[str, Any] = {
        "name": name,
        "type": str(raw.get("type") or "binary"),
        "source_columns": [str(column) for column in source_columns],
        "recipe": _normalise_recipe(raw.get("recipe")),
        "origin": origin,
        "legacy": bool(legacy),
        "label": str(raw.get("label") or ""),
        "codebook": raw.get("codebook"),
        "declared_by_spec": origin == "spec",
    }
    if legacy:
        declaration["legacy_key"] = str(raw.get("legacy_key") or "")
    return declaration


def _legacy_declaration(name: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    recipe_key = str(entry.get("recipe") or "")
    recipe = RECIPES[recipe_key]
    declaration = _normalise_declaration(
        name,
        {
            "type": entry.get("type") or "binary",
            "source_columns": [recipe["source"]],
            "label": entry.get("label") or "",
            "codebook": entry.get("codebook"),
        },
        origin="registry",
        legacy=True,
    )
    declaration["legacy_key"] = recipe_key
    declaration["recipe"] = {
        "version": 1,
        "kind": "legacy",
        "recipe_key": recipe_key,
        "sentinels": [],
        "output_labels": {},
        "missing_rule": recipe.get("description") or "",
    }
    return declaration


def validate_declaration(
    declaration: Mapping[str, Any], *, require_codebook: bool = False
) -> list[str]:
    name = str(declaration.get("name") or "?")
    problems: list[str] = []
    if not name or name == "?":
        problems.append("derived variable declaration has no name")
    if str(declaration.get("type") or "") not in DECLARED_TYPES:
        problems.append(
            f"derived variable {name!r}: type must be one of "
            f"{list(DECLARED_TYPES)}, got {declaration.get('type')!r}"
        )
    sources = declaration.get("source_columns") or []
    if not isinstance(sources, list) or not sources:
        problems.append(f"derived variable {name!r}: source_columns is required")
    elif len(sources) != 1:
        problems.append(
            f"derived variable {name!r}: threshold/recode recipes read exactly "
            f"one source column, got {sources}"
        )
    if require_codebook and not declaration.get("codebook"):
        problems.append(f"derived variable {name!r}: codebook citation is required")
    if not declaration.get("legacy"):
        recipe = declaration.get("recipe") or {}
        problems.extend(validate_recipe(name, recipe))
        if str(declaration.get("type")) == "binary" and isinstance(
            recipe.get("output_labels"), dict
        ):
            keys = {str(key) for key in recipe["output_labels"]}
            if keys != {"0", "1"}:
                problems.append(
                    f"derived variable {name!r}: a binary variable's "
                    f"output_labels must be keyed 0/1, got {sorted(keys)}"
                )
    return problems


def _declaration_mirror_problems(
    spec_declaration: Mapping[str, Any], registry_declaration: Mapping[str, Any]
) -> list[str]:
    name = spec_declaration.get("name")
    problems: list[str] = []
    if spec_declaration.get("recipe") != registry_declaration.get("recipe"):
        problems.append(
            f"derived variable {name!r}: the locked spec's recipe does not equal "
            "the registry's recipe (the spec-lock mirror check)"
        )
    if [str(column) for column in spec_declaration.get("source_columns") or []] != [
        str(column) for column in registry_declaration.get("source_columns") or []
    ]:
        problems.append(
            f"derived variable {name!r}: spec source_columns differ from the "
            "registry's"
        )
    if str(spec_declaration.get("type")) != str(registry_declaration.get("type")):
        problems.append(
            f"derived variable {name!r}: type differs from the registry's "
            f"({spec_declaration.get('type')!r} vs "
            f"{registry_declaration.get('type')!r})"
        )
    return problems


def merge_locked_derived_variables(
    spec: Optional[Mapping[str, Any]],
    locked_spec: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Carry the locked spec's derived_variables into the run's research spec.

    The ProblemFormulator rewrites research_spec.json from the LLM response, so
    the locked spec's derived_variables list must be carried explicitly (it is
    not in main.SPEC_KEYS_HONOURED yet). Every other research-spec field is
    left untouched.
    """
    merged = dict(spec or {})
    declared = merged.get("derived_variables")
    if isinstance(declared, list) and declared:
        return merged
    locked_declared = (locked_spec or {}).get("derived_variables")
    if isinstance(locked_declared, list) and locked_declared:
        merged["derived_variables"] = json.loads(json.dumps(locked_declared))
    return merged


def resolve_derived_variables(
    spec: Optional[Mapping[str, Any]],
    registry: Optional[Mapping[str, Any]],
    *,
    strict: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The merged declaration set plus the reasons it is not usable.

    Registry entries and locked-spec entries must mirror each other (the
    spec-lock rule). A spec that declares a derived variable the registry does
    not know is a problem in strict mode -- extraction is strict; the
    page-check reader is not.
    """
    spec = spec or {}
    registry = registry or {}
    problems: list[str] = []
    resolved: dict[str, dict[str, Any]] = {}
    variable_entries = registry_variable_entries(registry)
    registry_derived = registry.get("derived_variables") or {}
    if registry_derived and not isinstance(registry_derived, dict):
        problems.append("registry derived_variables must be a mapping")
        registry_derived = {}
    # Phase 1i I18: a run resolves ONLY the derived recipes its own spec uses.
    # Phase 1h resolved every registry recipe and wrote them all to
    # data_manifest.json, so every dev DataEngineer prompt listed the HO-3-only
    # derived variables. A declared recipe the spec never names is not carried,
    # not built and not reported.
    used_names = spec_referenced_names(spec)

    for name in registry_derived:
        if name not in used_names:
            continue
        raw = registry_derived.get(name)
        if not isinstance(raw, dict):
            problems.append(f"registry derived_variables.{name} must be an object")
            continue
        curated = variable_entries.get(name) or {}
        merged_raw = dict(raw)
        merged_raw.setdefault("type", curated.get("type"))
        merged_raw.setdefault("source_columns", curated.get("source_columns"))
        merged_raw.setdefault("label", curated.get("label"))
        merged_raw.setdefault("codebook", curated.get("codebook"))
        declaration = _normalise_declaration(name, merged_raw, origin="registry")
        for problem in validate_declaration(declaration, require_codebook=True):
            problems.append(problem)
        resolved[name] = declaration

    # Registry curated legacy derived variables (e.g. dropout_derived).
    # Phase 1i I18: only when this spec names the variable (a dev ITR cell used
    # to build and list the paired study's dropout_derived too).
    for name, entry in variable_entries.items():
        if not entry.get("derived") or name in resolved:
            continue
        if name not in used_names:
            continue
        recipe_key = str(entry.get("recipe") or "")
        if recipe_key in RECIPES:
            resolved[name] = _legacy_declaration(name, entry)
        else:
            problems.append(
                f"registry variable {name!r} is derived: true but recipe "
                f"{recipe_key!r} is not a certified recipe"
            )

    spec_derived = spec.get("derived_variables")
    if spec_derived is not None and not isinstance(spec_derived, list):
        problems.append("spec derived_variables must be a list")
        spec_derived = []
    for raw in spec_derived or []:
        if not isinstance(raw, dict):
            problems.append("spec derived_variables entries must be objects")
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            problems.append("spec derived_variables entry has no name")
            continue
        declaration = _normalise_declaration(name, raw, origin="spec")
        for problem in validate_declaration(declaration, require_codebook=False):
            problems.append(problem)
        if name in resolved:
            problems.extend(_declaration_mirror_problems(declaration, resolved[name]))
        elif strict:
            problems.append(
                f"derived variable {name!r}: the locked spec declares it but the "
                "dataset registry has no derived_variables recipe (the spec-lock "
                "mirror check cannot pass)"
            )
        resolved[name] = declaration

    # A spec that uses a registry-declared derived variable by name (e.g. as its
    # treatment) still counts as needing it. On the frozen HO-2 specs the
    # explicit declaration is present; this keeps older/hand-written specs from
    # silently falling back to another column.
    for name, role in spec_role_variables(spec).items():
        if name in resolved:
            resolved[name]["declared_by_spec"] = True
            if role and not resolved[name].get("label"):
                resolved[name]["roles"] = sorted(
                    set(resolved[name].get("roles") or []) | {role}
                )
    return resolved, problems


# ---------------------------------------------------------------------------
# Building and checking derived columns
# ---------------------------------------------------------------------------
def apply_derived(
    name: str, declaration: Mapping[str, Any], frame: pd.DataFrame
) -> pd.Series:
    """Build one declared derived column from the frame's declared source."""
    if declaration.get("legacy"):
        key = str(declaration.get("legacy_key") or "")
        if key not in RECIPES:
            raise RecipeError(
                f"derived variable {name!r}: unknown legacy recipe {key!r}"
            )
        return apply_recipe(key, frame)
    sources = [str(column) for column in declaration.get("source_columns") or []]
    if len(sources) != 1:
        raise RecipeError(
            f"derived variable {name!r}: recipe needs exactly one source column, "
            f"got {sources}"
        )
    source = sources[0]
    if source not in frame.columns:
        raise DerivedVariableError(
            f"derived variable {name!r}: source column {source!r} is absent from "
            "the analytic input; a missing source is a failure to report, never "
            "a reason to choose another variable"
        )
    return apply_recipe_object(
        name,
        declaration.get("recipe") or {},
        frame[source],
        dtype=str(declaration.get("type") or "binary"),
    )


def _values_equal(left: Any, right: Any) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    if pd.isna(left) or pd.isna(right):
        return False
    try:
        return bool(abs(float(left) - float(right)) <= 1e-9)
    except (TypeError, ValueError):
        return _text(left) == _text(right)


def compare_derived_series(
    delivered: pd.Series, expected: pd.Series, *, limit: int = 5
) -> tuple[int, list[dict[str, Any]]]:
    """(mismatch count, first *limit* {row, expected, delivered} examples)."""
    delivered = delivered.reset_index(drop=True)
    expected = expected.reset_index(drop=True)
    mismatches: list[dict[str, Any]] = []
    count = 0
    for position in range(len(expected)):
        left = delivered.iloc[position] if position < len(delivered) else float("nan")
        right = expected.iloc[position]
        if not _values_equal(left, right):
            count += 1
            if len(mismatches) < limit:
                mismatches.append(
                    {
                        "row": position,
                        "expected": _json_scalar(right),
                        "delivered": _json_scalar(left),
                    }
                )
    if len(delivered) != len(expected):
        count += abs(len(delivered) - len(expected))
    return count, mismatches


def _json_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _finding(
    message: str,
    *,
    where: str = "analytic_input.csv",
    snippet: str = "",
) -> dict[str, Any]:
    return {
        "code": FACT_CODE,
        "severity": "error",
        "message": message,
        "where": where,
        "snippet": snippet[:240],
        "source": "derived_recipes",
    }


def check_analytic_input_frame(
    frame: pd.DataFrame,
    declarations: Mapping[str, Mapping[str, Any]],
    spec: Optional[Mapping[str, Any]] = None,
    *,
    only_declared: bool = False,
) -> dict[str, Any]:
    """Recompute every declared derived column from its source and compare.

    Returns {"ok", "findings", "checked"}. A finding is always
    spec_variable_substituted (error). "A column built from anything else" is
    detected two ways: the declared source is absent while the derived column
    is present, or the delivered column does not reproduce from the declared
    source (+recipe).
    """
    findings: list[dict[str, Any]] = []
    checked: dict[str, Any] = {}
    for name, declaration in (declarations or {}).items():
        declare = bool(declaration.get("declared_by_spec"))
        if only_declared and not declare:
            continue
        sources = [str(column) for column in declaration.get("source_columns") or []]
        record: dict[str, Any] = {
            "type": declaration.get("type"),
            "sources": sources,
            "present": name in frame.columns,
            "sources_present": all(column in frame.columns for column in sources),
        }
        checked[name] = record
        if name not in frame.columns:
            # A registry-declared derived variable the spec never needs is not
            # expected in this run's extract (e.g. first_gen_derived for an ITR
            # spec). Only a variable the spec requires must be present.
            if declare:
                findings.append(
                    _finding(
                        f"declared derived column {name!r} is absent from the "
                        "analytic input (the extractor must build it from "
                        f"{sources}); substituting another column is not allowed"
                    )
                )
            continue
        missing = [column for column in sources if column not in frame.columns]
        if missing:
            record["mismatches"] = None
            findings.append(
                _finding(
                    f"derived column {name!r} is present but its declared "
                    f"source column(s) {missing} are absent; the column was built "
                    "from something else"
                )
            )
            continue
        try:
            expected = apply_derived(name, declaration, frame)
        except (RecipeError, DerivedVariableError) as exc:
            record["error"] = str(exc)
            findings.append(
                _finding(f"derived column {name!r} cannot be rebuilt: {exc}")
            )
            continue
        mismatches, examples = compare_derived_series(frame[name], expected)
        record["mismatches"] = mismatches
        record["examples"] = examples
        if mismatches:
            examples_text = json.dumps(examples, ensure_ascii=False)
            findings.append(
                _finding(
                    f"derived column {name!r} does not reproduce from its "
                    f"declared source {sources} with the declared recipe "
                    f"({mismatches} row(s) differ, e.g. {examples_text}); the "
                    "delivered column was built from something else"
                )
            )
    # spec variables that are not derived still must be present (I30: the
    # extractor carries every spec variable; the DE never substitutes).
    declarations = declarations or {}
    for name, role in spec_role_variables(spec).items():
        if name in declarations:
            continue
        if name in frame.columns:
            continue
        findings.append(
            _finding(
                f"spec {role or 'variable'} {name!r} is absent from the analytic "
                "input; a missing source is a failure to report, never a reason "
                "to choose another variable"
            )
        )
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for finding in findings:
        key = (str(finding.get("code")), str(finding.get("message")))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(finding)
    checked["_ok"] = not deduped
    return {"ok": not deduped, "findings": deduped, "checked": checked}


def check_analytic_input_file(
    path: str,
    declarations: Mapping[str, Mapping[str, Any]],
    spec: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    if not path or not os.path.exists(path):
        return {
            "ok": False,
            "findings": [
                _finding(
                    "analytic_input.csv is absent; the deterministic extraction "
                    "did not produce the extract the run must use"
                )
            ],
            "checked": {},
        }
    frame = pd.read_csv(path, low_memory=False)
    return check_analytic_input_frame(frame, declarations, spec)


# ---------------------------------------------------------------------------
# The spec's own variables, by role
# ---------------------------------------------------------------------------
def _add_role(target: dict[str, str], value: Any, role: str) -> None:
    if isinstance(value, str) and value.strip():
        target.setdefault(value.strip(), role)
    elif isinstance(value, dict):
        variable = value.get("variable")
        if isinstance(variable, str) and variable.strip():
            target.setdefault(variable.strip(), role)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _add_role(target, item, role)


def spec_role_variables(spec: Optional[Mapping[str, Any]]) -> dict[str, str]:
    """Derived/raw variables the spec names by role (for the missing check)."""
    spec = spec or {}
    names: dict[str, str] = {}
    for key, role in (
        ("outcome_variable", "outcome"),
        ("outcome", "outcome"),
        ("treatment", "treatment"),
        ("group_variable", "group"),
        ("grouping_vars", "group"),
        ("subgroup_analyses", "subgroup"),
        ("predictor_set", "predictor"),
        ("predictors", "predictor"),
        ("adjustment_set", "adjustment"),
        ("adjustment_covariates", "adjustment"),
        ("sensitivity_adjustment_set", "sensitivity_adjustment"),
        ("rule_covariates", "rule_covariate"),
        ("heterogeneity_subgroups", "heterogeneity_subgroup"),
        ("item_columns", "item"),
        ("cluster_variable", "cluster"),
        ("weight_variable", "weight"),
        ("post_variable", "post"),
    ):
        if key in spec:
            _add_role(names, spec.get(key), role)
    return names


def _walk_spec_strings(node: Any, out: set[str]) -> None:
    """Collect every non-empty string anywhere in a spec object."""
    if isinstance(node, dict):
        for value in node.values():
            _walk_spec_strings(value, out)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _walk_spec_strings(item, out)
    elif isinstance(node, str):
        text = node.strip()
        if text:
            out.add(text)


def spec_referenced_names(spec: Optional[Mapping[str, Any]]) -> set[str]:
    """Every name the spec references, by role or as a literal string.

    Phase 1i I18: extraction resolves only the derived recipes its own spec
    uses. A name counts as used when the spec names it by role
    (spec_role_variables: outcome/treatment/predictors/adjustment/items/...) or
    when the name appears as a string anywhere in the spec (an explicit
    derived_variables declaration, an operationalization note, a method result
    key). This is deliberately inclusive: resolving a recipe the spec does not
    use is the leak the check exists to stop.
    """
    names: set[str] = set(spec_role_variables(spec))
    _walk_spec_strings(spec or {}, names)
    return names


# ---------------------------------------------------------------------------
# Finalize page-check producer adapter (same signature as the other producers)
# ---------------------------------------------------------------------------
def _declarations_from_artifact(
    output_dir: str, spec: Optional[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    manifest: dict[str, Any] = {}
    manifest_path = os.path.join(output_dir, "data_manifest.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError):
            manifest = {}
    declarations: dict[str, dict[str, Any]] = {}
    raw_declarations = manifest.get("derived_variables")
    if isinstance(raw_declarations, dict):
        for name, raw in raw_declarations.items():
            if isinstance(raw, dict):
                declarations[str(name)] = _normalise_declaration(
                    str(name), raw, origin="manifest"
                )
    spec = spec or {}
    for raw in spec.get("derived_variables") or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "")
        if name and name not in declarations:
            declarations[name] = _normalise_declaration(name, raw, origin="spec")
            declarations[name]["declared_by_spec"] = True
    return declarations


def collect_findings(
    output_dir: str,
    config: Optional[dict] = None,
    tex: Optional[str] = None,
    results: Optional[dict] = None,
    spec: Optional[dict] = None,
) -> list[dict]:
    """Page-check producer: verify the released analytic input's derived columns.

    This is defense in depth. spec_variable_substituted blocks at ENGINEERING
    (before finalize); finalize's FAIL_CLOSED_FINDING_CODES comment records that
    it is not a finalize fail-closed code. If a config names this producer it
    re-checks the artifact and reports the finding; it cannot set a release
    flag.
    """
    analytic_path = os.path.join(output_dir, "analytic_input.csv")
    if not os.path.exists(analytic_path):
        return []
    declarations = _declarations_from_artifact(output_dir, spec)
    if not declarations:
        return []
    for declaration in declarations.values():
        declaration.setdefault("declared_by_spec", True)
    outcome = check_analytic_input_file(analytic_path, declarations, spec)
    return list(outcome.get("findings") or [])


__all__ = [
    "RECIPES",
    "SCHEMA_VERSION",
    "RecipeError",
    "DerivedVariableError",
    "SpecVariableSubstitutedError",
    "FACT_CODE",
    "apply_recipe",
    "apply_recipe_object",
    "validate_recipe",
    "validate_declaration",
    "resolve_derived_variables",
    "merge_locked_derived_variables",
    "apply_derived",
    "compare_derived_series",
    "check_analytic_input_frame",
    "check_analytic_input_file",
    "spec_role_variables",
    "spec_referenced_names",
    "collect_findings",
]
