"""Phase 1f section 3: a missing package in a declared analysis is a fact.

Phase 1e's r3 image silently lost dowhy and econml. All twelve causal and ITR
cells recorded "No module named 'dowhy'" for the refuters (and econml for the
causal forest), the preflight checked only the R packages, so
environment_missing -- fail-closed since Phase 1b -- never fired. The Writer
then described the failed analyses in prose.

This module reads the run's own artifacts: a declared analysis whose recorded
error is a package-import failure means the environment is missing a declared
dependency, whether the analysis is primary or secondary. The orchestrator
turns that into the environment_missing release fact and ends the run with no
manuscript (section 3); nothing here invents a result.

It reads only error-shaped fields: an analysis block's error/errors/notes/
detail, and the run-level errors/warnings lists. Ordinary prose is never
scanned, so a manuscript sentence cannot trip it.
"""
from __future__ import annotations

import re
from typing import Any, Iterator, Optional

#: Strings that mean "this package is not in the environment".
_MISSING_PACKAGE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"no module named\s+['\"]?(?P<package>[A-Za-z0-9_.]+)", re.IGNORECASE),
    re.compile(
        r"there is no package called\s+['\"](?P<package>[^'\"]+)['\"]",
        re.IGNORECASE,
    ),
    re.compile(r"modulenotfounderror", re.IGNORECASE),
    re.compile(r"\bimporterror\b", re.IGNORECASE),
    re.compile(r"package or namespace load failed", re.IGNORECASE),
    re.compile(r"cannot import name\s+['\"]?(?P<package>[A-Za-z0-9_.]+)", re.IGNORECASE),
)

#: Fields in a result/data-report block that carry a failure, not prose.
_ERROR_FIELDS: tuple[str, ...] = ("error", "errors", "notes", "detail", "message")

#: Prefixes that mean "this cell is an analysis result / a failure record".
_ANALYSIS_TOKENS: tuple[str, ...] = (
    "estimates", "measurement_results", "sensitivity", "results",
    "primary", "analysis", "refuters", "models",
)

_MAX_DEPTH = 12


def _missing_package(text: str) -> Optional[str]:
    for pattern in _MISSING_PACKAGE_RES:
        match = pattern.search(text or "")
        if not match:
            continue
        package = None
        try:
            package = match.group("package")
        except (IndexError, KeyError):
            package = None
        return package or "a package"
    return None


def _iter_error_strings(node: Any, path: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], str]]:
    """(path, text) for every error-shaped string under node."""
    if len(path) > _MAX_DEPTH:
        return
    if isinstance(node, dict):
        for key, value in node.items():
            key_text = str(key)
            if key_text in _ERROR_FIELDS or key_text in ("warnings",):
                for text in _flatten_strings(value):
                    yield path + (key_text,), text
            else:
                yield from _iter_error_strings(value, path + (key_text,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _iter_error_strings(value, path + (str(index),))


def _flatten_strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _flatten_strings(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _flatten_strings(value)


def _declared_methods(spec: dict[str, Any] | None) -> set[str]:
    declared: set[str] = set()
    if not isinstance(spec, dict):
        return declared
    primary = spec.get("primary_analysis")
    if isinstance(primary, dict) and primary.get("method"):
        declared.add(str(primary["method"]).lower())
    for key in ("method_battery", "required_analyses", "secondary_methods"):
        value = spec.get(key)
        if isinstance(value, list):
            declared.update(str(item).lower() for item in value)
    if spec.get("primary_method"):
        declared.add(str(spec["primary_method"]).lower())
    return declared


def _analysis_is_declared(path: tuple[str, ...], declared: set[str]) -> bool:
    text = ".".join(path).lower()
    if any(token in text for token in _ANALYSIS_TOKENS):
        return True
    return any(method and method in text for method in declared)


def environment_missing_from_artifacts(
    results: dict[str, Any] | None,
    data_report: dict[str, Any] | None = None,
    spec: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """The environment_missing record for this run's artifacts, or None.

    A record is returned only when an error-shaped string names a package that
    is not importable and the field sits under an analysis result. The record
    names the analysis path and the package; the summary is what the release
    decision records as environment_missing.
    """
    declared = _declared_methods(spec)
    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for source_name, source in (("results", results), ("data_report", data_report)):
        if not isinstance(source, dict):
            continue
        for path, text in _iter_error_strings(source, (source_name,)):
            package = _missing_package(text)
            if package is None:
                continue
            analysis_path = ".".join(path)
            key = (analysis_path, package)
            if key in seen:
                continue
            seen.add(key)
            findings.append(
                {
                    "source": source_name,
                    "analysis": analysis_path,
                    "package": package,
                    "declared": _analysis_is_declared(path, declared),
                    "detail": text[:300],
                }
            )
    if not findings:
        return None
    # A declared analysis is the failure the owner cares about; an undeclared
    # one is recorded but only a declared failure sets environment_missing.
    declared_findings = [item for item in findings if item["declared"]]
    if not declared_findings:
        return None
    packages = sorted({item["package"] for item in declared_findings})
    analyses = sorted({item["analysis"] for item in declared_findings})
    summary = (
        "a declared analysis failed on a package that is not in the "
        "environment (" + ", ".join(packages) + "); recorded at "
        + ", ".join(analyses[:3])
        + ("" if len(analyses) <= 3 else " and more")
    )
    return {
        "found": True,
        "summary": summary,
        "packages": packages,
        "analyses": analyses,
        "findings": declared_findings,
        "n_findings": len(declared_findings),
    }
