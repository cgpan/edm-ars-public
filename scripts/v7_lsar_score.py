#!/usr/bin/env python
"""V7 calibrated All-Sonnet LSAR (T6 warm-cache) scorer for falsifier-clean V7 papers.

Leaves all frozen Phase 1j ledgers and cap registers completely untouched.
- Refuses to score any run unless ``v7_posthoc_falsifier.json`` (or specified
  ``--falsifier-file``) records ``clean: true``.
- Runs review #1 synchronously to warm Anthropic Stage 4 prompt cache on the
  paper text, then runs reviews #2 and #3 concurrently (3 reviews total ->
  median overall score compared against AERA_OPEN P25 = 5.925).
- Writes ``<run_dir>/v7_lsar_score.json`` with median score, per-dimension
  medians, per-review scores, and exact measured spend.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import phase1i_lsar as base  # noqa: E402
import phase1j_lsar as p1j_lsar  # noqa: E402

AERA_OPEN_P25 = 5.925


def _run_one_lsar(paper: Path, venue: str, out_dir: Path, timeout_s: int) -> dict[str, Any]:
    lsar = base.lsar_root()
    python = lsar / ".venv" / "bin" / "python"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(lsar)
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(python),
            "scripts/run_review.py",
            str(paper),
            "--venue",
            venue,
            "--force",
            "--output-dir",
            str(out_dir),
        ],
        cwd=lsar,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    collected = base.collect_review(out_dir) if proc.returncode == 0 else None
    return {
        "returncode": proc.returncode,
        "output_dir": str(out_dir),
        "stderr_tail": (proc.stderr or "")[-400:],
        "collected": collected,
    }


def score_run_dir(
    run_dir: Path,
    *,
    venue: str = "AERA_OPEN",
    n_reviews: int = 3,
    falsifier_file: str = "v7_posthoc_falsifier.json",
    timeout_s: int = 900,
    config_path: Path = ROOT / "runs" / "v7_claude_default.yaml",
) -> dict[str, Any]:
    f_path = run_dir / falsifier_file
    if not f_path.is_file():
        return {"cell": run_dir.name, "scored": False, "reason": f"missing {falsifier_file}"}
    f_rec = json.loads(f_path.read_text(encoding="utf-8"))
    if not f_rec.get("clean"):
        return {
            "cell": run_dir.name,
            "scored": False,
            "reason": f"not falsifier-clean (errors={f_rec.get('n_errors')})",
        }
    pdf = run_dir / "paper.pdf"
    if not pdf.is_file():
        return {"cell": run_dir.name, "scored": False, "reason": "missing paper.pdf"}

    lsar_dir = run_dir / "lsar_v7"
    lsar_dir.mkdir(parents=True, exist_ok=True)
    # Reuse already-completed LSAR review dirs if at least n_reviews exist on disk
    # (prevents paying twice when resuming or recovering after a post-review error).
    existing_runs: list[dict[str, Any]] = []
    for sub in sorted(lsar_dir.glob("review_*")):
        if not sub.is_dir():
            continue
        col = base.collect_review(sub)
        if isinstance(col, dict) and isinstance(col.get("overall"), (int, float)):
            existing_runs.append({"returncode": 0, "output_dir": str(sub), "collected": col})

    if len(existing_runs) >= n_reviews:
        runs = existing_runs[:n_reviews]
    else:
        stamp = str(int(time.time()))
        needed = n_reviews - len(existing_runs)
        start_idx = len(existing_runs) + 1
        # Warm Stage 4 cache with first new review synchronously, then run remaining concurrently
        r1 = _run_one_lsar(pdf, venue, lsar_dir / f"review_{start_idx}_{stamp}", timeout_s)
        runs = list(existing_runs) + [r1]
        if needed > 1:
            with ThreadPoolExecutor(max_workers=max(1, needed - 1)) as pool:
                futs = [
                    pool.submit(
                        _run_one_lsar,
                        pdf,
                        venue,
                        lsar_dir / f"review_{i}_{stamp}",
                        timeout_s,
                    )
                    for i in range(start_idx + 1, start_idx + needed)
                ]
                for fut in futs:
                    runs.append(fut.result())

    pricing, _src = p1j_lsar.load_pricing(config_path)
    reviews: list[dict[str, Any]] = []
    total_cost = 0.0
    for r in runs:
        col = r.get("collected")
        if not isinstance(col, dict):
            continue
        usage = col.get("usage") or {}
        cost = p1j_lsar.usage_cost(usage, pricing)
        total_cost += cost
        reviews.append(
            {
                "overall": col.get("overall"),
                "dimensions": col.get("dimensions") or {},
                "recommendation": col.get("recommendation"),
                "cost_usd": round(cost, 6),
                "output_dir": r["output_dir"],
            }
        )

    overalls = [
        float(rev["overall"])
        for rev in reviews
        if isinstance(rev.get("overall"), (int, float))
    ]
    overall_median = round(float(statistics.median(overalls)), 4) if overalls else None
    dim_names = sorted({k for rev in reviews for k in (rev.get("dimensions") or {})})
    dim_medians: dict[str, float] = {}
    for d in dim_names:
        vals = [
            float(rev["dimensions"][d])
            for rev in reviews
            if isinstance((rev.get("dimensions") or {}).get(d), (int, float))
        ]
        if vals:
            dim_medians[d] = round(float(statistics.median(vals)), 4)

    result = {
        "schema_version": "v7-lsar-score/1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cell": run_dir.name,
        "venue": venue,
        "scored": bool(overalls),
        "n_reviews_completed": len(overalls),
        "n_reviews_requested": n_reviews,
        "overall_scores": overalls,
        "overall_median": overall_median,
        "aera_open_p25": AERA_OPEN_P25,
        "clears_aera_open_p25": bool(overall_median is not None and overall_median >= AERA_OPEN_P25),
        "dimension_medians": dim_medians,
        "cost_usd": round(total_cost, 6),
        "reviews": reviews,
    }
    (run_dir / "v7_lsar_score.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Score falsifier-clean V7 runs with T6 cached LSAR.")
    parser.add_argument("--run-dir", action="extend", nargs="+", required=True)
    parser.add_argument("--venue", default="AERA_OPEN")
    parser.add_argument("--n-reviews", type=int, default=3)
    parser.add_argument("--falsifier-file", default="v7_posthoc_falsifier.json")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    medians: list[float] = []
    total_spend = 0.0
    for raw in args.run_dir:
        res = score_run_dir(
            Path(raw).resolve(),
            venue=args.venue,
            n_reviews=args.n_reviews,
            falsifier_file=args.falsifier_file,
            timeout_s=args.timeout,
        )
        total_spend += float(res.get("cost_usd") or 0.0)
        if res.get("scored") and isinstance(res.get("overall_median"), (int, float)):
            medians.append(float(res["overall_median"]))
            tag = "PASS>=P25" if res["clears_aera_open_p25"] else "BELOW_P25"
            print(
                f"[{tag:9s}] {res['cell']}: median={res['overall_median']:.3f} "
                f"(scores={res['overall_scores']}) cost=${res['cost_usd']:.4f}"
            )
        else:
            print(f"[SKIPPED  ] {res['cell']}: {res.get('reason')}")
    if medians:
        print(
            f"\nBatch LSAR median={statistics.median(medians):.3f} "
            f"(n={len(medians)}, vs AERA_OPEN P25 {AERA_OPEN_P25}) | spend=${total_spend:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
