#!/usr/bin/env python
"""Option A Replay Harness — V7 Post-Compile PDF Falsifier + Surgical Repair Loop.

Non-destructively copies existing compiled run directories into fresh sibling
``*_repaired`` directories, executes ``run_pdf_falsifier_repair_loop()`` with
``_compile_release()`` and deterministic ``lowercase_sentence_starts`` check,
then runs an independent ``scripts/v7_falsifier_check.py`` audit on each
repaired PDF to measure exact before-vs-after cleanliness and dollar spend.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from scripts.v7_falsifier_check import audit_run_dir
from src.finalize import _compile_release
from src.latex_sentence_checks import lowercase_sentence_starts
from src.pdf_falsifier_repair import run_pdf_falsifier_repair_loop


def _before_error_count(src_dir: Path) -> tuple[int | None, int | None]:
    for fname in ("v7_posthoc_falsifier_deepseek.json", "v7_posthoc_falsifier.json"):
        fp = src_dir / fname
        if fp.is_file():
            j = json.loads(fp.read_text(encoding="utf-8"))
            return j.get("n_errors"), j.get("n_warnings")
    return None, None


def replay_cell(
    src_dir: Path,
    dest_dir: Path,
    config: dict[str, Any],
    *,
    max_passes: int = 2,
    provider: str = "deepseek",
    model: str = "deepseek-flash",
) -> dict[str, Any]:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(src_dir, dest_dir)
    # Remove prior post-hoc falsifier outputs inside the fresh copy so the new
    # independent audit writes fresh results cleanly.
    for old_f in ("v7_posthoc_falsifier_deepseek.json", "v7_posthoc_falsifier.json", "pdf_falsifier_repair.json"):
        fp = dest_dir / old_f
        if fp.is_file():
            fp.unlink()

    before_e, before_w = _before_error_count(src_dir)
    logs: list[str] = []

    def _log(msg: str) -> None:
        logs.append(msg)
        print(f"  [{dest_dir.name}] {msg}", flush=True)

    loop_cfg = dict(config)
    loop_cfg.setdefault("v7", {})
    loop_cfg["v7"] = dict(loop_cfg["v7"])
    loop_cfg["v7"]["pdf_falsifier_repair"] = {
        "enabled": True,
        "max_passes": max_passes,
        "max_findings_per_pass": 8,
        "provider": provider,
        "model": model,
    }

    rep = run_pdf_falsifier_repair_loop(
        str(dest_dir),
        loop_cfg,
        compile_fn=lambda: _compile_release(str(dest_dir), loop_cfg, _log),
        log=_log,
        force_enable=True,
        max_passes_override=max_passes,
    )

    # Verify zero newly introduced citation_subject_missing / lowercase starts.
    tex_after = (dest_dir / "paper.tex").read_text(encoding="utf-8")
    lc_findings = lowercase_sentence_starts(tex_after)

    # Independent fresh post-hoc audit on the repaired PDF.
    posthoc = audit_run_dir(
        dest_dir,
        provider=provider,
        model=model,
        config_path=ROOT / "runs" / "v7_deepseek_default.yaml",
    )

    summary = {
        "cell": src_dir.name,
        "dest_dir": str(dest_dir),
        "before_errors": before_e,
        "before_warnings": before_w,
        "loop_passes": rep.get("passes_executed"),
        "loop_stopped_reason": rep.get("stopped_reason"),
        "loop_repairs_applied": rep.get("total_repairs_applied"),
        "loop_cost_usd": (rep.get("usage") or {}).get("cost_usd", 0.0),
        "lowercase_starts_after": len(lc_findings),
        "after_errors": posthoc.get("n_errors"),
        "after_warnings": posthoc.get("n_warnings"),
        "after_clean": posthoc.get("clean"),
        "posthoc_audit_cost_usd": (posthoc.get("usage") or {}).get("cost_usd", 0.0),
        "remaining_errors": [
            {"page": f.get("page"), "why": f.get("why")}
            for f in (posthoc.get("findings") or [])
            if f.get("severity") == "error" or not f.get("severity_recognised")
        ],
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay V7 Post-Compile PDF Falsifier Repair on existing cells.")
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--suffix", default="_pfr")
    parser.add_argument("--config", default=str(ROOT / "runs" / "v7_deepseek_default.yaml"))
    parser.add_argument("--max-passes", type=int, default=2)
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--summary-out", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for raw in args.run_dir:
        src = Path(raw).resolve()
        dest = src.parent / f"{src.name}{args.suffix}"
        print(f"\n=== Replaying {src.name} -> {dest.name} ===", flush=True)
        res = replay_cell(
            src,
            dest,
            cfg,
            max_passes=args.max_passes,
            provider=args.provider,
            model=args.model,
        )
        results.append(res)
        print(
            f"  RESULT {src.name}: {res['before_errors']}E/{res['before_warnings']}W -> "
            f"{res['after_errors']}E/{res['after_warnings']}W (clean={res['after_clean']}, "
            f"repairs={res['loop_repairs_applied']}, lc={res['lowercase_starts_after']}, "
            f"loop=${res['loop_cost_usd']:.4f}, audit=${res['posthoc_audit_cost_usd']:.4f})",
            flush=True,
        )

    tot_before = sum(int(r["before_errors"] or 0) for r in results)
    tot_after = sum(int(r["after_errors"] or 0) for r in results)
    n_clean = sum(1 for r in results if r["after_clean"])
    tot_loop = sum(float(r["loop_cost_usd"] or 0.0) for r in results)
    tot_aud = sum(float(r["posthoc_audit_cost_usd"] or 0.0) for r in results)
    print("\n=== OPTION A REPLAY SUMMARY ===", flush=True)
    print(
        f"Clean: {n_clean}/{len(results)} | Total errors: {tot_before} -> {tot_after} | "
        f"Loop spend: ${tot_loop:.4f} | Independent audit spend: ${tot_aud:.4f} | "
        f"Combined: ${tot_loop + tot_aud:.4f}",
        flush=True,
    )
    if args.summary_out:
        Path(args.summary_out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
