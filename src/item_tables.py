"""Phase 1g section 7.2 I35: per-factor item statistics - the contract side.

The item-table builder now lives in src/tables.py (_build_items, with
_ctt_item_blocks): it reads the flat P1_ctt.items shape and the per-factor
P1_ctt.<factor>.items shape, and it builds the real table for the released
ho_psy_interest_r1.  This module owns the display-contract side of the same fix
so the two files do not have to grow a second copy of the knowledge:

* ITEM_TABLE_REQUIRES - the requirement the display contract should name.  The
  contract resolver already splits a requirement on "|" and walks "*" segments,
  so the second alternative matches P1_ctt.<factor>.items.
* item_table_sources / item_table_available - the same flat/per-factor
  resolution the builder uses, for tests and for any caller that needs to know
  whether the host can build the display.
"""

from __future__ import annotations

import re
from typing import Any

ITEM_TABLE_ID = "psy_tab1_items"

ITEM_TABLE_REQUIRES = (
    "measurement_results.P1_ctt.items"
    "|measurement_results.P1_ctt.*.items"
)


def _measurement(results: dict[str, Any] | None) -> dict[str, Any]:
    payload = (results or {}).get("measurement_results")
    return payload if isinstance(payload, dict) else {}


def _items_of(block: Any) -> list[dict[str, Any]]:
    if not isinstance(block, dict):
        return []
    items = block.get("items")
    if not isinstance(items, list):
        return []
    return [row for row in items if isinstance(row, dict)]


def _n_of(block: dict[str, Any]) -> float | None:
    for key in ("n_persons", "n_complete", "n"):
        value = block.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def item_table_sources(
    results: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """The item-statistics blocks the run recorded, in order.

    Returns [{factor: str, items: list, n_complete: float|None}].  A flat
    P1_ctt.items block yields one record with factor=""; a per-factor P1_ctt
    yields one record per factor mapping.  Empty when the run recorded no item
    statistics at all.
    """
    measurement = _measurement(results)
    ctt = measurement.get("P1_ctt")
    if not isinstance(ctt, dict):
        return []
    flat = _items_of(ctt)
    if flat:
        return [{"factor": "", "items": flat, "n_complete": _n_of(ctt)}]
    sources: list[dict[str, Any]] = []
    for factor, block in ctt.items():
        items = _items_of(block)
        if not items:
            continue
        sources.append(
            {
                "factor": str(factor),
                "items": items,
                "n_complete": _n_of(block),
            }
        )
    return sources


def item_table_paths(results: dict[str, Any] | None) -> list[str]:
    """The result paths that hold this run's item statistics."""
    measurement = _measurement(results)
    ctt = measurement.get("P1_ctt")
    if not isinstance(ctt, dict):
        return []
    if _items_of(ctt):
        return ["measurement_results.P1_ctt.items"]
    paths = []
    for factor, block in ctt.items():
        if _items_of(block):
            paths.append("measurement_results.P1_ctt." + str(factor) + ".items")
    return paths


_NUMERIC_LABEL_RE = re.compile(r"^-?\d+$")


def canonical_response_labels(
    labels: Any, *, where: str = "response_labels"
) -> dict[str, int]:
    """The canonical label -> code response-label map, or ValueError.

    Phase 1i section 4.2 I19: one direction is canonical for every reader (the
    DataEngineer prompt, the spec, the task template): label -> code.  A
    mapping in the other direction is rejected here instead of being silently
    mis-read as a label; registry banks in the old direction are converted by
    registry_response_labels() when the registry is loaded.
    """
    if labels is None:
        return {}
    if not isinstance(labels, dict):
        raise ValueError(f"{where} must be a label -> code mapping")
    canonical: dict[str, int] = {}
    for key, value in labels.items():
        label = str(key).strip()
        if not label:
            raise ValueError(f"{where} has an empty response label")
        if _NUMERIC_LABEL_RE.match(label):
            raise ValueError(
                f"{where} maps a code ({label!r}) to a label ({value!r}); the "
                "canonical direction is label -> code"
            )
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(
                f"{where}[{label!r}] is not an integer response code: {value!r}"
            )
        try:
            code = int(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{where}[{label!r}] is not an integer response code: {value!r}"
            )
        canonical[label] = code
    return canonical


def registry_response_label_direction(labels: Any, *, where: str = "response_labels") -> dict[str, int]:
    """Detect and convert a registry bank's response_labels to label -> code.

    Phase 1i section 4.2 I19 (K26): one frozen ELS registry bank stores
    code -> label ({"1": "Not important", ...}) while every consumer documents
    label -> code.  The frozen registry bytes cannot change, so the conversion
    happens where the registry is loaded: a map whose keys are all response
    codes has its pairs inverted; a map already in the canonical direction is
    returned unchanged.  Anything else is a ValueError, so a malformed bank is
    never silently cast.
    """
    if labels is None:
        return {}
    if not isinstance(labels, dict):
        raise ValueError(f"{where} must be a label -> code or code -> label mapping")
    if not labels:
        return {}
    keys = [str(key).strip() for key in labels]
    if keys and all(_NUMERIC_LABEL_RE.match(key) for key in keys):
        inverted: dict[str, int] = {}
        for key, value in labels.items():
            label = str(value).strip()
            if not label or _NUMERIC_LABEL_RE.match(label):
                raise ValueError(
                    f"{where} maps a response code to a non-label ({value!r})"
                )
            try:
                code = int(str(key).strip())
            except (TypeError, ValueError):
                raise ValueError(
                    f"{where}[{key!r}] is not an integer response code"
                )
            if label in inverted:
                raise ValueError(f"{where} repeats the response label {label!r}")
            inverted[label] = code
        return inverted
    return canonical_response_labels(labels, where=where)


def registry_response_labels(
    registry: dict[str, Any],
    *,
    where: str = "item_banks",
) -> dict[str, dict[str, int]]:
    """Every item bank's response_labels in the canonical label -> code form.

    Called on the registry as it is loaded: the frozen YAML keeps its bytes,
    and every consumer downstream sees one direction.  Returns bank name ->
    canonical map (banks without response_labels are skipped).
    """
    banks = registry.get("item_banks") if isinstance(registry, dict) else None
    if not isinstance(banks, dict):
        return {}
    out: dict[str, dict[str, int]] = {}
    for bank_name, bank in banks.items():
        if not isinstance(bank, dict):
            continue
        labels = bank.get("response_labels")
        if labels is None:
            continue
        out[str(bank_name)] = registry_response_label_direction(
            labels, where=f"{where}.{bank_name}.response_labels"
        )
    return out


def canonical_registry(registry: Any) -> dict[str, Any]:
    """The registry with every item bank's response_labels label -> code.

    Phase 1i section 4.2 I19 (K26): registry loaders call this once, so every
    consumer downstream sees the canonical direction even though the frozen
    YAML keeps its old-direction bytes.  The input is not mutated; a registry
    without item banks is returned unchanged.
    """
    if not isinstance(registry, dict):
        return {}
    banks = registry.get("item_banks")
    if not isinstance(banks, dict):
        return dict(registry)
    converted: dict[str, Any] = {}
    for bank_name, bank in banks.items():
        if not isinstance(bank, dict) or "response_labels" not in bank:
            converted[bank_name] = bank
            continue
        try:
            canonical = registry_response_label_direction(
                bank.get("response_labels"),
                where=f"item_banks.{bank_name}.response_labels",
            )
        except (ValueError, TypeError):
            converted[bank_name] = bank
            continue
        copy = dict(bank)
        copy["response_labels"] = canonical
        converted[bank_name] = copy
    result = dict(registry)
    result["item_banks"] = converted
    return result


def item_table_available(
    results: dict[str, Any] | None,
    spec: dict[str, Any] | None = None,
    data_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Whether the host can build the item table, and from which paths.

    Phase 1h J2: the answer is the builder's own predicate --
    tables.table_display_status calls build_apa_table -- so the display
    contract cannot list this table as host-buildable when the builder returns
    None.  That also covers the case the container-level requirement cannot
    see: a P1_ctt mapping whose item rows record no readable response
    distribution (the shape the Analyst retry must catch).
    """
    from src import tables

    results = results if isinstance(results, dict) else {}
    sources = item_table_sources(results)
    factors = [source["factor"] for source in sources if source["factor"]]
    status = tables.table_display_status(
        ITEM_TABLE_ID, spec, results, data_report=data_report
    )
    available = bool(status.get("available"))
    return {
        "available": available,
        "paths": item_table_paths(results),
        "factors": factors,
        "n_rows": sum(len(source["items"]) for source in sources),
        "missing": [] if available else ["measurement_results.P1_ctt.items"],
        "reason": str(status.get("reason") or ""),
    }
