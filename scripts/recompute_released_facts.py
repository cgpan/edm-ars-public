#!/usr/bin/env python
"""Recompute the release facts from released files (Phase 1g section 2.1).

Usage:
  .venv/bin/python scripts/recompute_released_facts.py --phase p1f
  .venv/bin/python scripts/recompute_released_facts.py --run-dir output/p1f_xxx

Writes runs/<phase>_released_fact_check.json and prints a summary.  A cell is
listed when a recomputed fact disagrees with the fact finalize.json stored; the
exit code is 1 when any mismatch is found (the invariant is "the record is the
files", so a mismatch is a real defect, not a warning).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.released_facts import compare_facts, compare_with_stored  # noqa: E402


def _config_for(root: Path) -> dict:
    """The verification.finalize block the archived cells ran with, if present."""
    for candidate in (
        root / "runs" / "configs" / "p1f_rev2.yaml",
        root / "runs" / "configs" / "p1g_rev2.yaml",
    ):
        if not candidate.exists():
            continue
        try:
            import yaml

            payload = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001 - a missing config is not a check failure
            continue
        verification = (payload.get("verification") or {}).get("finalize") or {}
        return dict(verification)
    return {}


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=str(ROOT / "output"))
    parser.add_argument("--phase", default="p1f")
    parser.add_argument("--run-dir")
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)

    config = _config_for(ROOT)
    run_dirs = []
    if args.run_dir:
        run_dirs = [Path(args.run_dir)]
    else:
        root = Path(args.output_root)
        if not root.exists():
            raise SystemExit("REFUSING: " + str(root) + " does not exist")
        run_dirs = sorted(
            path for path in root.iterdir() if path.is_dir() and path.name.startswith("p" + args.phase[1:] + "_")
        )
        if not run_dirs:
            run_dirs = sorted(
                path for path in root.iterdir() if path.is_dir() and path.name.startswith("p1" + args.phase[-1] + "_")
            )
    results = []
    mismatched = []
    for run_dir in run_dirs:
        if not (run_dir / "finalize.json").exists():
            continue
        try:
            record = compare_facts(run_dir, {}, config) if args.run_dir else compare_with_stored(str(run_dir), config)
        except Exception as exc:  # noqa: BLE001 - one bad cell never hides the rest
            record = {"cell": run_dir.name, "error": type(exc).__name__ + ": " + str(exc)}
            record["mismatches"] = [{"fact": "recomputation_error", "stored": None, "recomputed": None}]
        results.append(record)
        if record.get("mismatches"):
            mismatched.append(record)
    payload = {
        "phase": args.phase,
        "n_cells": len(results),
        "n_cells_with_mismatch": len(mismatched),
        "cells": results,
    }
    out = Path(args.json_out or (ROOT / "runs" / (args.phase + "_released_fact_check.json")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("cells:", len(results), "with mismatch:", len(mismatched), "->", out)
    for record in mismatched:
        print(" ", record["cell"], [item["fact"] for item in record["mismatches"]])
    return 1 if mismatched else 0


if __name__ == "__main__":
    raise SystemExit(main())
