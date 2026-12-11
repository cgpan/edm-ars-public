#!/usr/bin/env python
"""Paired before/after evaluation over finished run directories.

Reads a manifest of arms -> spec -> run directories, derives the five
deterministic metrics from each run's own artifacts, and prints the paired
difference per metric with a bootstrap interval over specs.

Manifest shape (JSON):

    {
      "before": {"specA": ["runs/before/specA/r1", "runs/before/specA/r2"]},
      "after":  {"specA": ["runs/after/specA/r1"]}
    }

Usage:
    python scripts/evaluate.py manifest.json [--json out.json] [--boot 2000]

Nothing here calls a model. An arm with one regeneration per spec reports an
sd of None, not 0, so "we ran it once" cannot be read as "the runs agree".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import (  # noqa: E402
    METRICS,
    compare_arms,
    compute_run_metrics,
    summarise_arm,
)


def _load_arm(entry: dict[str, list[str]], arm: str) -> dict:
    """spec_id -> merged RunMetrics over its regenerations.

    Regenerations of one spec are averaged by the comparison function, so they
    are kept as lists here: collapsing them early would hide run-to-run
    variance, which the brief says must be measured before any improvement is
    claimed.
    """
    out: dict[str, object] = {}
    for spec_id, run_dirs in entry.items():
        for index, run_dir in enumerate(run_dirs):
            metrics = compute_run_metrics(run_dir, arm=arm, spec_id=spec_id)
            out[f"{spec_id}#{index}"] = metrics
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="JSON file mapping arms to spec run dirs")
    parser.add_argument("--json", default=None, help="write the full report here")
    parser.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    args = parser.parse_args(argv)

    data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    before = _load_arm(data.get("before") or {}, "before")
    after = _load_arm(data.get("after") or {}, "after")
    if not before or not after:
        print("manifest needs non-empty 'before' and 'after'", file=sys.stderr)
        return 2

    report = {
        "before": summarise_arm(before),  # type: ignore[arg-type]
        "after": summarise_arm(after),  # type: ignore[arg-type]
        "comparison": compare_arms(before, after, n_boot=args.boot),  # type: ignore[arg-type]
        "n_before_runs": len(before),
        "n_after_runs": len(after),
    }

    print(f"{len(before)} before run(s), {len(after)} after run(s)")
    print(f"{'metric':32} {'before':>10} {'after':>10} {'diff':>8} {'95% CI':>20} {'pairs':>6}")
    for metric in METRICS:
        comparison = report["comparison"]["metrics"][metric]
        b = report["before"][metric]["mean"]
        a = report["after"][metric]["mean"]
        if comparison["n_pairs"] == 0:
            print(f"{metric:32} {str(b):>10} {str(a):>10} {'-':>8} {'not comparable':>20} {'0':>6}")
            continue
        print(
            f"{metric:32} {b:>10.3f} {a:>10.3f} "
            f"{comparison['mean_difference']:>8.3f} "
            f"[{comparison['ci_lower']:>7.3f},{comparison['ci_upper']:>7.3f}] "
            f"{comparison['n_pairs']:>6}"
        )

    dropped = report["comparison"]["dropped"]
    if any(dropped.values()):
        print("\nDropped (unmeasured in at least one arm): "
              + ", ".join(f"{k}={v}" for k, v in dropped.items() if v))

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nfull report: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
