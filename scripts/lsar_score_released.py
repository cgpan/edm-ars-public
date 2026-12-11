#!/usr/bin/env python
"""Median-of-3 LSAR-Sonnet review of Phase 1c released papers (§6 quality).

Writes exactly three reviews per paper into unique output directories, keeps
the per-dimension scores, and writes lsar_scores.json beside each paper. It
does not tune anything; it measures.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LSAR = ROOT.parent / "LSAR-public"
OUT = LSAR / "outputs"
DIMENSIONS = [
    "Clarity of Communication",
    "Empirical Support / Results",
    "Ethics, Fairness & Equity",
    "Methodological Rigor",
    "Novelty",
    "Relevance",
    "Significance & Impact",
    "Theoretical/Conceptual Grounding",
]


def review_once(paper: Path, venue: str, index: int, timeout_s: int) -> dict:
    unique = OUT / (
        f"phase1c_{paper.parent.name.lower()[:40]}_{index}_"
        f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    )
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(LSAR)
    proc = subprocess.run(
        [
            str(LSAR / ".venv" / "bin" / "python"),
            "scripts/run_review.py",
            str(paper),
            "--venue",
            venue,
            "--force",
            "--output-dir",
            str(unique),
        ],
        cwd=LSAR,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    return {
        "paper": str(paper),
        "index": index,
        "returncode": proc.returncode,
        "output_dir": str(unique),
        "stderr": (proc.stderr or "")[-500:],
    }


def collect(output_dir: Path) -> dict | None:
    scores = output_dir / "scores.json"
    review = output_dir / "review.json"
    if not (scores.exists() and review.exists()):
        return None
    try:
        data = json.loads(scores.read_text())
        rev = json.loads(review.read_text())
    except (OSError, ValueError):
        return None
    dims = {
        item.get("name"): item.get("score")
        for item in data.get("dimensions") or []
        if item.get("name")
    }
    return {
        "overall": data.get("overall_score"),
        "dimensions": dims,
        "strengths": len(rev.get("strengths") or []),
        "weaknesses": len(rev.get("weaknesses") or []),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("papers", nargs="+")
    parser.add_argument("--venue", default="AERA_OPEN")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=2400)
    args = parser.parse_args()
    jobs = []
    for paper in args.papers:
        resolved = Path(paper).resolve()
        if not resolved.exists():
            print(f"MISSING {resolved}")
            continue
        for index in range(3):
            jobs.append((resolved, index))
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(review_once, paper, args.venue, index, args.timeout): (paper, index)
            for paper, index in jobs
        }
        for future in as_completed(futures):
            paper, index = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                result = {"paper": str(paper), "index": index, "error": str(exc)}
            results.append(result)
            print(f"{'OK' if result.get('returncode') == 0 else 'FAIL'} {paper.name} #{index}", flush=True)
    by_paper: dict[str, list[dict]] = {}
    for result in results:
        if result.get("returncode") != 0:
            continue
        collected = collect(Path(result["output_dir"]))
        if collected:
            by_paper.setdefault(result["paper"], []).append(collected)
    for paper_path, reviews in by_paper.items():
        if len(reviews) < 2:
            continue
        med = statistics.median(r["overall"] for r in reviews if r["overall"] is not None)
        dims = {}
        for dim in DIMENSIONS:
            values = [r["dimensions"][dim] for r in reviews if dim in r["dimensions"]]
            if values:
                dims[dim] = statistics.median(values)
        payload = {
            "paper": paper_path,
            "venue": args.venue,
            "reviewer_model": "claude-sonnet-5-5",
            "n_reviews": len(reviews),
            "overall_median": med,
            "dimensions_median": dims,
            "reviews": reviews,
        }
        target = Path(paper_path).parent / "lsar_scores.json"
        target.write_text(json.dumps(payload, indent=2))
        print(f"wrote {target}: overall {med}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
