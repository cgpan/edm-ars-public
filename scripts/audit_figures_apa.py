#!/usr/bin/env python
"""Audit every run's figures and tables against the Phase 1e APA display contract.

Runs two deterministic batteries and writes machine-readable + human-readable
reports (the report generator consumes the JSON):

* §3.5 PDF-level figure checks: src.figure_checks.run_figure_checks
  (caption page, text-block containment, min font, raw codes, numbering,
  citation, sidecar recorded, required displays, degenerate/duplicate figures);
* §3.4 table layout: src.tables.audit_tables (booktabs only, no vertical
  rules, fixed precision, CIs in brackets, raw codes, notes) plus the APA
  display-table availability status for the spec that produced the run.

Read-only on output/. No network. Usage::

    .venv/bin/python scripts/audit_figures_apa.py \
        --root output --json runs/phase1e_figure_audit.json \
        --markdown runs/phase1e_figure_audit.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src import figure_checks as checks
from src import tables as tables_mod
from src.figure_contract import read_sidecars, required_displays_for

SPEC_NAMES = (
    "paired_prediction_dropout_v1",
    "x1mtheff_x4college",
    "x1mtheff_itr",
    "psy_els_mathse_calibration",
    "psy_hsls_matheff_invariance",
)


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _output_dir(run_dir: str) -> str:
    nested = os.path.join(run_dir, "output")
    return nested if os.path.isdir(nested) else run_dir


def _spec_for(run_dir: str, results: dict[str, Any]) -> Optional[dict[str, Any]]:
    task_id = str(results.get("task_id") or "")
    task_type = str(results.get("task_type") or "")
    candidates = []
    for name in SPEC_NAMES:
        path = os.path.join(REPO_ROOT, "runs", "fixtures", f"spec_{name}.json")
        payload = _read_json(path)
        if not isinstance(payload, dict):
            continue
        if task_id and payload.get("task_id") == task_id:
            return payload
        if task_type and payload.get("task_type") == task_type:
            candidates.append(payload)
    if len(candidates) == 1:
        return candidates[0]
    # fall back to the spec stored in the run's own artifacts, if any
    for base in (run_dir, os.path.join(run_dir, "output")):
        payload = _read_json(os.path.join(base, "research_spec.json"))
        if isinstance(payload, dict):
            return payload
    return None


def audit_run(run_dir: str) -> dict[str, Any]:
    output_dir = _output_dir(run_dir)
    results = _read_json(os.path.join(output_dir, "results.json")) or {}
    spec = _spec_for(run_dir, results if isinstance(results, dict) else {})
    entry: dict[str, Any] = {
        "run": os.path.basename(os.path.abspath(run_dir)),
        "has_pdf": bool(checks._find_pdf(run_dir, None)),  # noqa: SLF001
        "spec": spec.get("task_id") if isinstance(spec, dict) else None,
        "figure_findings": [],
        "table_findings": [],
        "figure_summary": {},
        "table_availability": {},
        "sidecars": {"total": 0, "recorded": 0},
        "required_displays": 0,
        "errors": [],
    }
    try:
        sidecars = read_sidecars(output_dir)
        entry["sidecars"] = {
            "total": len(sidecars),
            "recorded": sum(1 for sidecar in sidecars if sidecar.get("recorded") is True),
        }
        entry["figure_findings"] = checks.run_figure_checks(
            run_dir, spec=spec if isinstance(spec, dict) else None
        )
        entry["figure_summary"] = checks.summarise_findings(entry["figure_findings"])
        # 4.4 placement report + label-collision candidates (report-only: the
        # text-layer scan cannot tell a collision from text under an opaque box).
        pdf = checks._find_pdf(run_dir, None)  # noqa: SLF001
        if pdf:
            try:
                entry["blank_figure_pages"] = checks.blank_figure_pages(pdf)
            except Exception as exc:  # noqa: BLE001
                entry["errors"].append(f"blank page report: {type(exc).__name__}: {exc}")
            try:
                entry["label_collision_candidates"] = checks.figure_label_collision_report(pdf)
            except Exception as exc:  # noqa: BLE001
                entry["errors"].append(f"collision report: {type(exc).__name__}: {exc}")
        if isinstance(spec, dict):
            entry["required_displays"] = len(required_displays_for(spec))
            entry["table_availability"] = tables_mod.apa_table_status(
                spec, results, output_dir=output_dir
            )
    except checks.FigureCheckError as exc:  # PyMuPDF missing: record, do not crash the report
        entry["errors"].append(f"figure checks unavailable: {exc}")
    except Exception as exc:  # noqa: BLE001 - an audit must report, not die
        entry["errors"].append(f"{type(exc).__name__}: {exc}")
    try:
        entry["table_findings"] = tables_mod.audit_tables(output_dir)
    except Exception as exc:  # noqa: BLE001
        entry["errors"].append(f"table audit: {type(exc).__name__}: {exc}")
    return entry


def discover(root: str) -> list[str]:
    if not os.path.isdir(root):
        return []
    return [
        os.path.join(root, name)
        for name in sorted(os.listdir(root))
        if name.startswith(("p1k_", "p1e_", "p1f_")) and os.path.isdir(os.path.join(root, name))
    ]


def summarise(entries: list[dict[str, Any]]) -> dict[str, Any]:
    codes: dict[str, int] = {}
    table_codes: dict[str, int] = {}
    for entry in entries:
        for finding in entry["figure_findings"]:
            codes[finding["code"]] = codes.get(finding["code"], 0) + 1
        for finding in entry["table_findings"]:
            table_codes[finding["code"]] = table_codes.get(finding["code"], 0) + 1
    return {
        "n_runs": len(entries),
        "n_runs_with_pdf": sum(1 for entry in entries if entry["has_pdf"]),
        "figure_finding_counts": codes,
        "table_finding_counts": table_codes,
        "runs_with_fail_closed_figure_findings": [
            entry["run"] for entry in entries if entry["figure_summary"].get("fail_closed")
        ],
    }


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 1e display audit",
        "",
        f"{report['summary']['n_runs']} run(s), "
        f"{report['summary']['n_runs_with_pdf']} with a final PDF.",
        "",
        "## Figure checks (§3.5, fail-closed where marked)",
        "",
        "| run | figure findings | table findings | sidecars recorded | required displays |",
        "|---|---|---|---|---|",
    ]
    for entry in report["runs"]:
        figure_codes = ", ".join(
            f"{code} x{count}" for code, count in sorted(
                {
                    code: sum(1 for finding in entry["figure_findings"] if finding["code"] == code)
                    for code in {finding["code"] for finding in entry["figure_findings"]}
                }.items()
            )
        ) or "clean"
        table_codes = ", ".join(
            sorted({finding["code"] for finding in entry["table_findings"]})
        ) or "clean"
        availability = entry.get("table_availability") or {}
        required_text = (
            f"{availability.get('n_available', 0)}/{availability.get('n_required', 0)} tables"
            if availability
            else "--"
        )
        lines.append(
            f"| {entry['run']} | {figure_codes} | {table_codes} | "
            f"{entry['sidecars']['recorded']}/{entry['sidecars']['total']} | {required_text} |"
        )
    lines += ["", "## Counts by code", ""]
    for code, count in sorted(report["summary"]["figure_finding_counts"].items()):
        lines.append(f"- {code}: {count}")
    for code, count in sorted(report["summary"]["table_finding_counts"].items()):
        lines.append(f"- {code}: {count}")
    if not report["summary"]["figure_finding_counts"]:
        lines.append("- no figure findings")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.path.join(REPO_ROOT, "output"))
    parser.add_argument("--json", default=os.path.join(REPO_ROOT, "runs", "phase1e_display_audit.json"))
    parser.add_argument("--markdown", default=os.path.join(REPO_ROOT, "runs", "phase1e_display_audit.md"))
    args = parser.parse_args(argv)
    entries = [audit_run(run) for run in discover(args.root)]
    report = {"summary": summarise(entries), "runs": entries}
    for path in (args.json, args.markdown):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    with open(args.markdown, "w", encoding="utf-8") as handle:
        handle.write(to_markdown(report))
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
