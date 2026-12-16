#!/usr/bin/env python
"""V7 Claude Refill Gate Runner — 1-command validation once ANTHROPIC_API_KEY refills.

Executes the full V7 M3/M4 exit gate cleanly and resumably:
  1. Optional live Anthropic credit preflight check (skipped on --dry-run).
  2. 5-cell dev mini-bench + 1 unseen TIMSS 2023 run under runs/v7_claude_default.yaml.
  3. Post-hoc falsifier audit via BOTH Anthropic (Claude) and independent cross-family
     DeepSeek Flash (scripts/v7_falsifier_check.py).
  4. Calibrated All-Sonnet LSAR (scripts/v7_lsar_score.py, 3 warm-cache reviews) on
     every falsifier-clean paper (target median >= 6.00 vs AERA Open P25 = 5.925).
  5. Fail-closed Scientific KG v2 admission (FindingsMemory.admit_from_run_dir_atomic
     + attach_lsar_score_atomic).
  6. Deterministic M3 exit-gate evaluation + src/prose_checks.py retirement readiness.

Usage:
  # Preview full plan at $0:
  .venv/bin/python scripts/v7_claude_gate_runner.py --dry-run

  # Execute full gate once Claude API credits are refilled:
  .venv/bin/python scripts/v7_claude_gate_runner.py --prefix v7_claude_gate_r1
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

AERA_OPEN_P25 = 5.925
LSAR_TARGET_MEDIAN = 6.00
FALSIFIER_CLEAN_TARGET = 0.80
MEDIAN_COST_TARGET_USD = 1.65
HARD_COST_CAP_USD = 2.00

BENCHMARK_CELLS: tuple[dict[str, Any], ...] = (
    {
        "id": "paired_prediction_dropout_v1",
        "kind": "dev",
        "spec": "runs/fixtures/spec_paired_prediction_dropout_v1.json",
        "run_registry": None,
    },
    {
        "id": "x1mtheff_x4college",
        "kind": "dev",
        "spec": "runs/fixtures/spec_x1mtheff_x4college.json",
        "run_registry": None,
    },
    {
        "id": "x1mtheff_itr",
        "kind": "dev",
        "spec": "runs/fixtures/spec_x1mtheff_itr.json",
        "run_registry": None,
    },
    {
        "id": "psy_hsls_matheff_invariance",
        "kind": "dev",
        "spec": "runs/fixtures/spec_psy_hsls_matheff_invariance.json",
        "run_registry": None,
    },
    {
        "id": "psy_els_mathse_calibration",
        "kind": "dev",
        "spec": "runs/fixtures/spec_psy_els_mathse_calibration.json",
        "run_registry": None,
    },
    {
        "id": "timss2023_g8_usa_mathconf",
        "kind": "unseen",
        "spec": "output/p1j_r125_gen_timss2023_g8_usa_mathconf_stage/research_spec.json",
        "run_registry": "output/p1j_r125_gen_timss2023_g8_usa_mathconf_stage/registry.yaml",
    },
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def check_anthropic_credit_live(model: str = "claude-haiku-5-5") -> tuple[bool, str]:
    """Minimal 1-token ping to confirm ANTHROPIC_API_KEY has active credit."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return False, "ANTHROPIC_API_KEY not set in environment or .env"
    try:
        import anthropic  # type: ignore[import-not-found]

        client = anthropic.Anthropic(api_key=api_key)
        client.messages.create(
            model=model,
            max_tokens=4,
            messages=[{"role": "user", "content": "ok"}],
        )
        return True, f"Anthropic API healthy ({model})"
    except Exception as exc:  # noqa: BLE001
        return False, f"Anthropic API preflight failed: {exc}"


def build_cell_command(
    cell: dict[str, Any],
    *,
    config_path: str,
    output_dir: Path,
    python_exe: str = sys.executable,
) -> list[str]:
    cmd = [
        python_exe,
        "-m",
        "src.main",
        "--config",
        config_path,
        "--research-spec",
        str(cell["spec"]),
        "--output-dir",
        str(output_dir),
    ]
    if cell.get("run_registry"):
        cmd.extend(["--run-registry", str(cell["run_registry"])])
    return cmd


def evaluate_gate_from_dirs(
    cell_dirs: list[tuple[str, Path]],
    *,
    require_cross_family: bool = True,
) -> dict[str, Any]:
    """Deterministically evaluate M3/M4 exit criteria over completed run directories."""
    from src.stages.prose_checks_audit import audit_prose_checks

    rows: list[dict[str, Any]] = []
    costs: list[float] = []
    lsar_medians: list[float] = []
    n_released = 0
    n_both_clean = 0
    n_anth_clean = 0
    n_ds_clean = 0

    for cell_id, rdir in cell_dirs:
        rs = _read_json(rdir / "run_status.json") or {}
        rc = _read_json(rdir / "run_cost.json") or {}
        mf = _read_json(rdir / "micro_falsifier_report.json") or {}
        fa = _read_json(rdir / "v7_posthoc_falsifier.json") or {}
        fd = _read_json(rdir / "v7_posthoc_falsifier_deepseek.json") or {}
        ls = _read_json(rdir / "v7_lsar_score.json") or {}
        sp = _read_json(rdir / "style_pass.json") or {}

        released = bool(rs.get("released") is True)
        cost = rc.get("cost_usd")
        anth_clean = bool(fa.get("clean") is True)
        ds_clean = bool(fd.get("clean") is True)
        both_clean = anth_clean and (ds_clean if require_cross_family else True)
        lsar_med = ls.get("overall_median")

        if released:
            n_released += 1
        if isinstance(cost, (int, float)):
            costs.append(float(cost))
        if anth_clean:
            n_anth_clean += 1
        if ds_clean:
            n_ds_clean += 1
        if both_clean:
            n_both_clean += 1
        if isinstance(lsar_med, (int, float)):
            lsar_medians.append(float(lsar_med))

        rows.append(
            {
                "cell": cell_id,
                "run_dir": str(rdir),
                "released": released,
                "cost_usd": round(float(cost), 4) if isinstance(cost, (int, float)) else None,
                "micro_falsifier_clean": bool((mf.get("summary") or {}).get("falsifier_clean")),
                "anthropic_falsifier_clean": anth_clean,
                "anthropic_errors": fa.get("n_errors"),
                "deepseek_falsifier_clean": ds_clean,
                "deepseek_errors": fd.get("n_errors"),
                "both_falsifiers_clean": both_clean,
                "lsar_median": lsar_med,
                "style_ran": sp.get("ran"),
            }
        )

    total = max(len(cell_dirs), 1)
    clean_rate = n_both_clean / total
    med_cost = round(float(statistics.median(costs)), 4) if costs else None
    max_cost = round(float(max(costs)), 4) if costs else None
    med_lsar = round(float(statistics.median(lsar_medians)), 4) if lsar_medians else None

    checks = {
        "falsifier_clean_ge_80pct": clean_rate >= FALSIFIER_CLEAN_TARGET,
        "lsar_median_ge_6_00": (med_lsar is not None and med_lsar >= LSAR_TARGET_MEDIAN),
        "median_cost_le_1_65": (med_cost is not None and med_cost <= MEDIAN_COST_TARGET_USD),
        "max_cost_le_2_00": (max_cost is not None and max_cost <= HARD_COST_CAP_USD),
    }
    gate_passed = all(checks.values())
    prose_audit = audit_prose_checks(ROOT / "src" / "prose_checks.py", claude_m3_gate_verified=gate_passed)

    return {
        "schema_version": "v7-claude-gate-report/1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_cells": len(cell_dirs),
        "n_released": n_released,
        "n_anthropic_clean": n_anth_clean,
        "n_deepseek_clean": n_ds_clean,
        "n_both_clean": n_both_clean,
        "falsifier_clean_rate": round(clean_rate, 4),
        "lsar_median": med_lsar,
        "aera_open_p25": AERA_OPEN_P25,
        "median_cost_usd": med_cost,
        "max_cost_usd": max_cost,
        "checks": checks,
        "gate_passed": gate_passed,
        "prose_checks_retirement_eligible": gate_passed,
        "prose_checks_legacy_lines": prose_audit["summary"]["legacy_semantic_regex_lines"],
        "cells": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run V7 M3/M4 Claude Refill Validation Gate.")
    parser.add_argument("--config", default="runs/v7_claude_default.yaml")
    parser.add_argument("--prefix", default="v7_claude_gate_r1")
    parser.add_argument("--cross-family-provider", default="deepseek", choices=("deepseek", "gemini"))
    parser.add_argument("--cross-family-model", default="deepseek-flash")
    parser.add_argument("--lsar-reviews", type=int, default=3)
    parser.add_argument("--findings-memory", default="findings_memory/memory.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Print plan & verify paths at $0.")
    args = parser.parse_args(argv)

    cell_dirs = [(c["id"], ROOT / "output" / f"{args.prefix}_{c['id']}") for c in BENCHMARK_CELLS]

    if args.dry_run:
        print(f"DRY RUN — V7 Claude Refill Gate Plan (prefix={args.prefix}, config={args.config}):")
        missing = []
        for cell, (_, rdir) in zip(BENCHMARK_CELLS, cell_dirs):
            spec_ok = (ROOT / cell["spec"]).is_file()
            reg_ok = True if not cell["run_registry"] else (ROOT / cell["run_registry"]).is_file()
            if not (spec_ok and reg_ok):
                missing.append(cell["id"])
            cmd = build_cell_command(cell, config_path=args.config, output_dir=rdir)
            print(f"  - [{cell['kind']:6s}] {cell['id']} -> {rdir.name} (files_ok={spec_ok and reg_ok})")
            print(f"      {' '.join(cmd)}")
        print("Post-run steps:")
        print("  1. scripts/v7_falsifier_check.py --provider anthropic")
        print(f"  2. scripts/v7_falsifier_check.py --provider {args.cross_family_provider} --model {args.cross_family_model}")
        print(f"  3. scripts/v7_lsar_score.py --n-reviews {args.lsar_reviews} (falsifier-clean cells only)")
        print(f"  4. Scientific KG v2 admission -> {args.findings_memory}")
        print("  5. Evaluate M3/M4 exit gate + src/prose_checks.py retirement eligibility")
        return 0 if not missing else 1

    ok, msg = check_anthropic_credit_live()
    print(f"[Preflight] {msg}")
    if not ok:
        print("Stopping before spend. Top up ANTHROPIC_API_KEY and re-run this script.")
        return 2

    from src.findings_memory import FindingsMemory

    # 1. Execute benchmark cells (resumable: skip already-released cells)
    for cell, (_, rdir) in zip(BENCHMARK_CELLS, cell_dirs):
        rs = _read_json(rdir / "run_status.json")
        if rs and rs.get("released") is True:
            print(f"[Skip] {rdir.name} already released.")
            continue
        cmd = build_cell_command(cell, config_path=args.config, output_dir=rdir)
        print(f"[Run] {cell['id']} -> {rdir}")
        subprocess.run(cmd, cwd=str(ROOT), check=False)

    # 2. Falsifiers (Anthropic + Cross-Family) & LSAR on released cells
    released_dirs = [
        rdir for _, rdir in cell_dirs if (_read_json(rdir / "run_status.json") or {}).get("released") is True
    ]
    if released_dirs:
        dir_args = [str(d) for d in released_dirs]
        subprocess.run(
            [sys.executable, "scripts/v7_falsifier_check.py", "--provider", "anthropic", "--run-dir", *dir_args],
            cwd=str(ROOT),
            check=False,
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/v7_falsifier_check.py",
                "--provider",
                args.cross_family_provider,
                "--model",
                args.cross_family_model,
                "--run-dir",
                *dir_args,
            ],
            cwd=str(ROOT),
            check=False,
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/v7_lsar_score.py",
                "--n-reviews",
                str(args.lsar_reviews),
                "--run-dir",
                *dir_args,
            ],
            cwd=str(ROOT),
            check=False,
        )

    # 3. Fail-closed Scientific KG v2 admission + LSAR attachment
    for _, rdir in cell_dirs:
        admitted, reasons, _ = FindingsMemory.admit_from_run_dir_atomic(
            str(ROOT / args.findings_memory),
            rdir,
            require_posthoc_clean=True,
        )
        ls = _read_json(rdir / "v7_lsar_score.json")
        if admitted and ls and isinstance(ls.get("overall_median"), (int, float)):
            FindingsMemory.attach_lsar_score_atomic(
                str(ROOT / args.findings_memory), rdir.name, float(ls["overall_median"])
            )
        print(f"[KG v2] {rdir.name}: admitted={admitted} ({'; '.join(reasons) or 'ok'})")

    # 4. Evaluate M3/M4 gate and persist summary report
    report = evaluate_gate_from_dirs(cell_dirs, require_cross_family=True)
    report_path = ROOT / "output" / f"{args.prefix}_gate_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nGate summary written -> {report_path}")
    print(
        f"GATE PASSED: {report['gate_passed']} | clean={report['n_both_clean']}/{report['n_cells']} "
        f"| LSAR median={report['lsar_median']} (target >= {LSAR_TARGET_MEDIAN}) "
        f"| median cost=${report['median_cost_usd']}"
    )
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
