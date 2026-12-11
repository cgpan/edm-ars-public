#!/usr/bin/env python
"""Verify data_registry/literature_seeds.yaml against Crossref / OpenAlex.

Phase 1e section 5.1: seeds are chosen per TOPIC and METHOD, and every seed is
verified through the APIs before it is stored. This script is the only writer
of the verification records:

* each work is resolved through Crossref (bibliographic search) and, when a
  DOI is known, through OpenAlex direct lookups (work by DOI, source by id for
  is_core / h_index / DOAJ);
* a work counts as verified only when a record title matches the stored title
  (token Jaccard >= 0.8; for a book, a main title contained in the stored
  title with year and first author matching), the year is within one year and
  the first-author family name matches;
* unverifiable works are dropped from the registry and recorded, with their
  checks, in the dropped_seeds section - they are never injected;
* every API response is cached under .cache/literature/ (outside the repo),
  requests are polite, and the client has a hard request budget.

Usage:
    python scripts/seed_references.py                  # verify, print summary
    python scripts/seed_references.py --write          # also refresh the YAML
    python scripts/seed_references.py --recheck        # re-verify cached seeds
    python scripts/seed_references.py --only meredith1993 --only chen2007
    python scripts/seed_references.py --refresh-venues # fill OpenAlex venue data
    python scripts/seed_references.py --require-all    # exit 1 on any drop

The pipeline never calls this script: a run only reads verified records, so a
run cannot fail because Crossref is slow (OPEN_QUESTIONS Q16).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.literature_seeds import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    METHODS_CANON_MIN,
    SEEDS_PATH,
    TOPIC_CANON_MIN,
    LiteratureAPI,
    canon_topics,
    refresh_venue_record,
    summarize_registry,
    verify_registry,
)


def read_registry(path: Path) -> dict[str, Any]:
    """Read the seed YAML without the pipeline cache (this script writes it)."""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path} is not a YAML mapping")
    return data


def write_registry(path: Path, payload: dict[str, Any]) -> None:
    """Write the refreshed registry (UTF-8, insertion order kept)."""
    import yaml

    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )


def canon_reachability(payload: dict[str, Any]) -> dict[str, Any]:
    """Check that each spec family can meet the section-8 canon minimum.

    A family is reachable when its topic-canon lists hold at least 5 verified
    works and at least 3 of those are methods-canon works.
    """
    topics = canon_topics(payload)
    families = payload.get("spec_families") or {}
    report: dict[str, Any] = {}
    all_ok = True
    for family_name, block in families.items():
        if not isinstance(block, dict):
            continue
        topic_lists = [str(item) for item in (block.get("topic_canon") or [])]
        method_lists = [str(item) for item in (block.get("methods_canon") or [])]
        verified: dict[str, dict[str, Any]] = {}
        for topic_id in topic_lists:
            topic = topics.get(topic_id) or {}
            for work in topic.get("works") or []:
                if not isinstance(work, dict):
                    continue
                if str((work.get("verification") or {}).get("status") or "") != "verified":
                    continue
                verified[str(work.get("id") or "")] = {
                    "topic": topic_id,
                    "role": str(work.get("canon_role") or topic.get("role") or "topic"),
                }
        n_topic = len(verified)
        n_methods = sum(
            1
            for work_id, meta in verified.items()
            if meta["topic"] in method_lists and meta["role"] == "methods"
        )
        ok = n_topic >= TOPIC_CANON_MIN and n_methods >= METHODS_CANON_MIN
        all_ok = all_ok and ok
        report[family_name] = {
            "topic_canon": n_topic,
            "methods_canon": n_methods,
            "required": {"topic_canon": TOPIC_CANON_MIN, "methods_canon": METHODS_CANON_MIN},
            "reachable": ok,
        }
    return {"ok": all_ok, "families": report}


def venue_summary(payload: dict[str, Any]) -> dict[str, int]:
    """How many verified works carry an OpenAlex venue record."""
    available = unavailable = 0
    for topic in payload.get("topics") or []:
        if not isinstance(topic, dict):
            continue
        for work in topic.get("works") or []:
            if not isinstance(work, dict):
                continue
            if str((work.get("verification") or {}).get("status") or "") != "verified":
                continue
            record = work.get("venue_record") or {}
            if isinstance(record, dict) and record.get("availability") == "openalex":
                available += 1
            else:
                unavailable += 1
    return {"available": available, "unavailable": unavailable}


def refresh_all_venues(
    payload: dict[str, Any],
    api: LiteratureAPI,
    *,
    only_ids: Optional[Iterable[str]] = None,
) -> list[dict[str, Any]]:
    """Fill OpenAlex venue records for verified works that lack them."""
    wanted = {str(item) for item in (only_ids or [])}
    refreshed: list[dict[str, Any]] = []
    for topic in payload.get("topics") or []:
        if not isinstance(topic, dict):
            continue
        for work in topic.get("works") or []:
            if not isinstance(work, dict):
                continue
            if wanted and str(work.get("id") or "") not in wanted:
                continue
            if str((work.get("verification") or {}).get("status") or "") != "verified":
                continue
            record = work.get("venue_record") or {}
            if isinstance(record, dict) and record.get("availability") == "openalex":
                continue
            before = dict(record) if isinstance(record, dict) else {}
            updated = refresh_venue_record(dict(work), api)
            after = updated.get("venue_record") or {}
            if isinstance(after, dict) and after.get("availability") == "openalex":
                work["venue_record"] = after
                work["language"] = updated.get("language", work.get("language"))
                if updated.get("cited_by_count") is not None:
                    work["cited_by_count"] = updated.get("cited_by_count")
                refreshed.append(
                    {
                        "id": str(work.get("id") or ""),
                        "before": before.get("availability"),
                        "after": after.get("availability"),
                        "is_core": after.get("is_core"),
                        "h_index": after.get("h_index"),
                    }
                )
    return refreshed


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=str(SEEDS_PATH), help="seed YAML path")
    parser.add_argument(
        "--report",
        default=str(ROOT / "runs" / "seed_verification.json"),
        help="JSON report path",
    )
    parser.add_argument("--write", action="store_true", help="write the refreshed YAML")
    parser.add_argument("--recheck", action="store_true", help="re-verify cached seeds too")
    parser.add_argument(
        "--only", action="append", default=[], help="verify only this seed id (repeatable)"
    )
    parser.add_argument(
        "--refresh-venues",
        action="store_true",
        help="fill OpenAlex venue records (is_core/h_index/DOAJ)",
    )
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="exit 1 when a canon work was dropped or a family cannot meet the canon minimum",
    )
    parser.add_argument(
        "--max-requests", type=int, default=500, help="hard per-run API request budget"
    )
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="response cache")
    args = parser.parse_args(argv)

    seeds_path = Path(args.seeds)
    payload = read_registry(seeds_path)
    start = time.time()
    api = LiteratureAPI(max_requests=args.max_requests, cache_dir=Path(args.cache_dir))

    if args.refresh_venues:
        refreshed = refresh_all_venues(payload, api, only_ids=args.only)
        summary = summarize_registry(payload)
        result = {
            "schema": "seed_venue_refresh_v1",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seeds_path": str(seeds_path.resolve()),
            "n_refreshed": len(refreshed),
            "venues": refreshed,
            "api": api.stats.to_dict(),
            "elapsed_s": round(time.time() - start, 1),
            "summary": summary,
        }
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if args.write:
            write_registry(seeds_path, payload)
            print(f"wrote venue records to {seeds_path}")
        print(
            f"venues refreshed: {len(refreshed)} | api requests: "
            f"{api.stats.requests} (cache {api.stats.cache_hits}) | report: {report_path}"
        )
        if api.stats.budget_exhausted:
            print("WARNING: API budget exhausted; rerun --refresh-venues later", file=sys.stderr)
            return 1
        return 0

    payload, results = verify_registry(
        payload,
        api=api,
        only_ids=args.only or None,
        recheck=args.recheck,
        drop_unverified=True,
    )
    summary = summarize_registry(payload)
    reachability = canon_reachability(payload)
    venues = venue_summary(payload)
    dropped = [
        {
            "id": entry.get("id"),
            "topic": entry.get("topic"),
            "title": entry.get("title"),
            "reason": entry.get("reason"),
            "checks": entry.get("checks"),
        }
        for entry in payload.get("dropped_seeds") or []
    ]
    report = {
        "schema": "seed_verification_v2",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seeds_path": str(seeds_path.resolve()),
        "recheck": bool(args.recheck),
        "only": list(args.only),
        "summary": summary,
        "canon_reachability": reachability,
        "venue_availability": venues,
        "dropped_seeds": dropped,
        "api": api.stats.to_dict(),
        "api_errors": api.errors[-20:],
        "elapsed_s": round(time.time() - start, 1),
        "results": [
            {
                "id": entry.get("id"),
                "topic": entry.get("topic"),
                "status": entry.get("status"),
                "cached": entry.get("cached"),
                "sources": entry.get("sources"),
            }
            for entry in results
        ],
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.write:
        write_registry(seeds_path, payload)
        print(f"wrote refreshed registry to {seeds_path}")

    print()
    print(
        f"canon works: {summary['n_works']} | verified: {summary['n_verified']} | "
        f"dropped: {summary['n_dropped']} | methods: {summary['n_methods']}"
    )
    for topic_id, counts in (summary.get("topics") or {}).items():
        print(
            f"  {topic_id}: {counts['verified']}/{counts['n']} verified "
            f"({counts['methods']} methods)"
        )
    for family_name, block in (reachability.get("families") or {}).items():
        state = "OK" if block["reachable"] else "NOT REACHABLE"
        print(
            f"  family {family_name}: topic_canon={block['topic_canon']} "
            f"methods_canon={block['methods_canon']} -> {state}"
        )
    print(
        f"venue records: {venues['available']} openalex / {venues['unavailable']} unavailable"
    )
    print(
        f"api requests: {api.stats.requests} | cache hits: {api.stats.cache_hits} | "
        f"failures: {api.stats.failures} | elapsed {report['elapsed_s']}s"
    )
    for entry in dropped:
        checks = ", ".join(
            f"{check.get('source')}={check.get('status')}"
            for check in (entry.get("checks") or [])
        )
        print(f"  DROPPED {entry.get('id')} ({entry.get('topic')}): {checks}")
    print(f"report: {report_path}")

    if args.require_all and (dropped or not reachability.get("ok", False)):
        return 1
    if api.stats.budget_exhausted:
        print("WARNING: API budget exhausted; rerun to finish verification", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
