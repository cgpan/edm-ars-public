"""Per-spec registry context for LLM prompts (Phase 1h section 6.1, H5).

The Phase 1g LLM prompts embedded the WHOLE dataset registry in the DataEngineer,
Critic and ProblemFormulator messages. That leaked the held-out HO-3 entries
(and, in 1g, the HO-2 notes) into every dev prompt, and it is exactly what
"no leaks" forbids: every LLM prompt includes only the registry entries for the
variables its own spec uses.

This module returns a copy of the registry reduced to:
  * the top-level metadata blocks that describe the dataset (waves, missingness,
    survey design, tier-3 rules, common pitfalls) - never a variable bank entry;
  * the variable entries the spec names by role (outcome/treatment/predictors/
    adjustment/items/grouping/... via derived_recipes.spec_role_variables), plus
    the source columns of any derived variable those roles resolve to;
  * the derived-variable declarations those variables need (closure);
  * the item banks whose items the spec uses (plus their item labels/codebook).

A spec that names no variable (an open-ended run with no locked spec) keeps the
full registry: the filter is only meaningful when the run variable set is known.
The same function is called by all three prompt builders, so a held-out registry
entry cannot reach a prompt through one of them.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Optional

#: Top-level registry blocks that carry dataset description rather than variable
#: entries. Two variable-list blocks are deliberately excluded:
#: canonical_research_questions / seed_queries list whole research programmes and
#: would inject out-of-spec variable names into a prompt.
_KEEP_TOP_LEVEL = (
    "name",
    "full_name",
    "source",
    "documentation_url",
    "access",
    "data_structure",
    "levels",
    "multilevel_note",
    "csv_format_note",
    "waves",
    "temporal_order",
    "missingness",
    "survey_design",
    "tier",
    "tier3_exclusion_rules",
    "common_pitfalls",
)


def _spec_derived_declarations(spec: Optional[Mapping[str, Any]]) -> list[dict[str, Any]]:
    declared = (spec or {}).get("derived_variables")
    return [entry for entry in declared or [] if isinstance(entry, dict)]


def _iter_variable_entries(node: Any):
    """Yield every variable entry from a (possibly nested) registry section."""
    if isinstance(node, list):
        for entry in node:
            if isinstance(entry, dict):
                yield entry
    elif isinstance(node, Mapping):
        for value in node.values():
            yield from _iter_variable_entries(value)


def _variable_entry_for(name: str, variables: Mapping[str, Any]) -> dict[str, Any]:
    for entry in _iter_variable_entries(variables):
        if str(entry.get("name") or "").strip() == name:
            return entry
    return {}


def _filter_variable_node(node: Any, used: Mapping[str, str]) -> Any:
    """Filter a (possibly nested) variables section, pruning empty branches."""
    if isinstance(node, list):
        kept = []
        for entry in node:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            # A variable entry is kept only when the spec names it. A derived
            # entry whose SOURCE the spec uses is a different variable (for
            # example a binary locale derivation when the spec only adjusts for
            # the raw locale column); including it would leak an out-of-spec
            # entry.
            if name in used:
                kept.append(copy.deepcopy(entry))
        return kept
    if isinstance(node, Mapping):
        kept_dict: dict[str, Any] = {}
        for key, value in node.items():
            filtered = _filter_variable_node(value, used)
            if filtered:
                kept_dict[key] = filtered
        return kept_dict
    return None


def used_registry_names(
    registry: Optional[Mapping[str, Any]],
    spec: Optional[Mapping[str, Any]],
) -> dict[str, str]:
    """The variables the spec uses, with a role label for diagnostics."""
    from src.derived_recipes import spec_role_variables

    names: dict[str, str] = dict(spec_role_variables(spec))
    registry = registry or {}

    def add(name: Any, role: str) -> None:
        text = str(name or "").strip()
        if text:
            names.setdefault(text, role)

    for entry in _spec_derived_declarations(spec):
        add(entry.get("name"), "derived")
        for source in entry.get("source_columns") or []:
            add(source, "derived_source")
    registry_derived = registry.get("derived_variables") or {}
    for name in list(names):
        entry = registry_derived.get(name)
        if isinstance(entry, dict):
            for source in entry.get("source_columns") or []:
                add(source, "derived_source")
    return names


def registry_for_prompt(
    registry: Optional[Mapping[str, Any]],
    spec: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """A deep copy of the registry reduced to the entries the spec uses.

    Returns the registry unchanged when it is not a mapping, when the spec is not
    a mapping/empty, or when the spec names no variable at all (an open-ended run
    keeps the full registry).
    """
    if not isinstance(registry, Mapping) or not registry:
        return dict(registry or {})
    if not isinstance(spec, Mapping) or not spec:
        return copy.deepcopy(dict(registry))

    used = used_registry_names(registry, spec)
    if not used:
        return copy.deepcopy(dict(registry))

    variables = registry.get("variables") or {}
    derived = registry.get("derived_variables") or {}
    banks = registry.get("item_banks") or {}

    changed = True
    while changed:
        changed = False
        for name in list(used):
            entry = derived.get(name)
            if isinstance(entry, dict):
                for source in entry.get("source_columns") or []:
                    text = str(source or "").strip()
                    if text and text not in used:
                        used[text] = "derived_source"
                        changed = True
            for bank in (banks or {}).values():
                if not isinstance(bank, dict):
                    continue
                items = {str(item).strip() for item in (bank.get("items") or [])}
                if name in items:
                    for item in items:
                        if item not in used:
                            used[item] = "item"
                            changed = True
            variable = _variable_entry_for(name, variables)
            if isinstance(variable, dict):
                for source in variable.get("source_columns") or []:
                    text = str(source or "").strip()
                    if text and text not in used:
                        used[text] = "derived_source"
                        changed = True

    out: dict[str, Any] = {}
    for key in _KEEP_TOP_LEVEL:
        if key in registry:
            out[key] = copy.deepcopy(registry[key])

    filtered_variables = _filter_variable_node(variables, used)
    out["variables"] = filtered_variables if isinstance(filtered_variables, dict) else {}

    kept_derived: dict[str, Any] = {}
    for name, entry in (derived or {}).items():
        if name in used and isinstance(entry, dict):
            kept_derived[name] = copy.deepcopy(entry)
    if kept_derived:
        out["derived_variables"] = kept_derived

    kept_banks: dict[str, Any] = {}
    for bank_name, bank in (banks or {}).items():
        if not isinstance(bank, dict):
            continue
        items = {str(item).strip() for item in (bank.get("items") or [])}
        if items & set(used):
            kept_banks[bank_name] = copy.deepcopy(bank)
    if kept_banks:
        out["item_banks"] = kept_banks

    return out
