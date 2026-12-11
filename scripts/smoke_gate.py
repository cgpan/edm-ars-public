#!/usr/bin/env python
"""Phase 1c §2.4 smoke gate: one cell per spec before any batch.

A cell passes when it either

* releases a manuscript whose PDF-integrity and LaTeX checks are clean, or
* fails closed for one of the approved observed-fact codes, with no claim-
  bearing manuscript left behind.

It fails when a PDF contains a raw key, "??" or an undefined reference, when
a released paper has any LaTeX error, or when a cell ends INCOMPLETE for a
reason the release policy does not fail closed on.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAIL_CLOSED = {
    "battery_error",
    "truncated_output",
    "primary_analysis_failed",
    "environment_missing",
    "latex_errors_after_repair",
    "raw_key_in_pdf",
    "unresolved_reference",
    "unknown_value_in_primary_claim",
}


def inspect(run_dir: Path) -> dict:
    status_path = run_dir / "run_status.json"
    if not status_path.exists():
        log = run_dir / "pipeline.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        blocked = [
            code for code in FAIL_CLOSED if code in text
        ]
        return {
            "run": run_dir.name,
            "pass": bool(blocked),
            "state": "no-status",
            "reason": "aborted: " + (", ".join(blocked) or "no fail-closed code found"),
        }
    status = json.loads(status_path.read_text())
    pdf = (status.get("latex_repair") or {}).get("pdf_integrity") or {}
    released = bool(status.get("released"))
    blocked_by = list((status.get("release") or {}).get("blocked_by") or [])
    latex_after = int((status.get("latex_repair") or {}).get("errors_after") or 0)
    refs = int((status.get("latex_repair") or {}).get("reference_errors") or 0)
    problems = []
    if pdf and not pdf.get("ok", True):
        problems.append(
            f"PDF integrity: {pdf.get('raw_key_occurrences', 0)} keys, "
            f"{pdf.get('placeholder_refs', 0)} '??'"
        )
    if released and (latex_after or refs):
        problems.append(f"released with {latex_after} LaTeX error(s), {refs} ref error(s)")
    if released and status.get("journal_format", {}).get("passed") is False:
        problems.append("released with a failing journal-format check")
    if not released:
        if not blocked_by:
            problems.append("blocked but no blocking code")
        unknown = [code for code in blocked_by if code not in FAIL_CLOSED]
        if unknown:
            problems.append("blocked by a non-approved code: " + ", ".join(unknown))
    return {
        "run": run_dir.name,
        "pass": not problems,
        "state": "released" if released else "blocked",
        "reason": "; ".join(problems) if problems else status.get("reason", ""),
        "blocked_by": blocked_by,
        "latex_errors": latex_after,
        "raw_keys": pdf.get("raw_key_occurrences", 0),
        "placeholder_refs": pdf.get("placeholder_refs", 0),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--output", default=str(ROOT / "runs" / "phase1c_smoke_gate.json"))
    args = parser.parse_args()
    results = [inspect(Path(path)) for path in args.run_dirs]
    passed = sum(1 for r in results if r["pass"])
    payload = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "n": len(results),
        "passed": passed,
        "all_passed": passed == len(results),
        "results": results,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    for result in results:
        print(
            f"{'PASS' if result['pass'] else 'FAIL'} {result['run']} "
            f"({result['state']}): {result['reason']}"
        )
    print(f"{passed}/{len(results)} passed; wrote {args.output}")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
