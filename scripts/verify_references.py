#!/usr/bin/env python
"""Verify every reference in a run (or a bare references.bib) against public metadata.

PHASE1D_INSTRUCTIONS.md section 2.4: the verifier is pipeline code, run from the
pipeline (src/finalize.py calls src.citations.verify_and_fix_references). This
script is the deliberate, host-side instrument: it resolves a bibliography with
the same production transport and writes the same report shape, so a released
paper can be measured after the fact without editing it.

Lookup order: Crossref -> OpenAlex -> Semantic Scholar -> arXiv. DOIs resolve
directly at Crossref and ISBNs through OpenAlex. The transport uses the certifi
CA bundle (TLS is never disabled), retries HTTP 429/5xx/timeouts with
exponential backoff and Retry-After, rate-limits per host, sends a descriptive
User-Agent, and caches responses under .cache/references/.

Four outcomes are reported per reference:

    verified              -- a source returned the work
    unresolved_transient  -- a source was rate-limited/unreachable; retry later,
                             this is NOT evidence that the reference is bad
    unresolved            -- sources answered but none matched confidently
    not_found             -- every applicable source authoritatively said the
                             work does not exist

Usage:
    python scripts/verify_references.py RUN_DIR [RUN_DIR ...] [--report-dir DIR]
    python scripts/verify_references.py --bib PATH [--report PATH]
    python scripts/verify_references.py RUN_DIR --report PATH --json

Exits 0 when every reference is verified or only transiently unresolved and the
verified share meets --min-verified; exits 1 when a reference is not_found or the
share is below the floor; exits 2 on a usage/artifact error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.reference_resolver import (  # noqa: E402
    NOT_FOUND,
    RESOLVED,
    UNRESOLVED,
    UNRESOLVED_TRANSIENT,
    make_network_transport,
    parse_bibtex,
    verify_references,
)

REPORT_NAME = "references_verification.json"


def _configuration(args: argparse.Namespace) -> dict[str, Any]:
    """Transport settings for this invocation (never contains a credential)."""
    cache_dir = str(args.cache_dir) if args.cache_dir else str(REPO_ROOT / ".cache" / "references")
    if args.no_cache:
        cache_dir = ""
    return {
        "reference_verification": {
            "cache_dir": cache_dir,
            "cache_ttl_s": 7 * 24 * 3600.0,
            "timeout_s": args.timeout,
            "max_attempts": args.max_attempts,
            "backoff_base_s": args.backoff_base,
            "mailto": args.mailto,
        }
    }


def _summarise(summary: dict[str, Any], label: str) -> dict[str, Any]:
    counts = summary.get("counts", {})
    n = int(summary.get("n", 0))
    verified = int(summary.get("verified", counts.get(RESOLVED, 0)))
    transient = int(
        summary.get("unresolved_transient", counts.get(UNRESOLVED_TRANSIENT, 0))
    )
    unresolved = int(summary.get("unresolved", counts.get(UNRESOLVED, 0)))
    not_found = int(counts.get(NOT_FOUND, 0))
    share = round(verified / n, 4) if n else 0.0
    return {
        "label": label,
        "n": n,
        "verified": verified,
        "unresolved_transient": transient,
        "unresolved": unresolved,
        "not_found": not_found,
        "verified_share": share,
        "not_found_keys": summary.get("not_found_keys", []),
        "transient_keys": summary.get("transient_keys", []),
        "unresolved_keys": summary.get("unresolved_keys", []),
        "placeholder_authors": summary.get("placeholder_authors", []),
        "network": summary.get("network", {}),
    }


def _verify(
    references: list,
    config: dict[str, Any],
    *,
    offline: bool,
) -> dict[str, Any]:
    if offline:
        return {
            "counts": {
                RESOLVED: 0,
                NOT_FOUND: 0,
                UNRESOLVED: 0,
                UNRESOLVED_TRANSIENT: len(references),
            },
            "n": len(references),
            "verified": 0,
            "unresolved": 0,
            "unresolved_transient": len(references),
            "verified_share": 0.0,
            "not_found_keys": [],
            "unresolved_keys": [],
            "transient_keys": [reference.key for reference in references],
            "placeholder_authors": [
                reference.key for reference in references if reference.placeholder_author
            ],
            "resolutions": [],
            "network": {"mode": "offline"},
        }
    transport = make_network_transport(config)
    summary = verify_references(references, transport)
    summary["network"] = transport.stats_dict()
    return summary


def _print_summary(result: dict[str, Any], *, verbose: bool) -> None:
    print(
        f"{result['label']}: {result['n']} references: "
        f"{result['verified']} verified ({result['verified_share']:.1%}), "
        f"{result['unresolved_transient']} unresolved_transient, "
        f"{result['unresolved']} unresolved, "
        f"{result['not_found']} not found"
        + (
            ", placeholder author(s): " + ", ".join(result["placeholder_authors"])
            if result["placeholder_authors"]
            else ""
        )
    )
    if result.get("transient_keys"):
        print(
            "  transient (do NOT treat as bad references; re-run when the source "
            "is free): " + ", ".join(result["transient_keys"])
        )
    if result.get("not_found_keys"):
        print("  NOT FOUND: " + ", ".join(result["not_found_keys"]))
    if result.get("unresolved_keys"):
        print("  ambiguous (answered, no confident match): " + ", ".join(result["unresolved_keys"]))
    if verbose:
        network = result.get("network") or {}
        print(
            "  network: "
            + str(network.get("requests", 0))
            + " request(s), "
            + str(network.get("hits", 0))
            + " cache hit(s), "
            + str(network.get("retries", 0))
            + " retry(ies)"
            + (", cache " + str(network.get("cache_dir")) if network.get("cache_dir") else "")
        )


def _report_payload(
    summary: dict[str, Any], result: dict[str, Any], *, label: str
) -> dict[str, Any]:
    payload = dict(summary)
    payload["label"] = label
    payload["phase"] = "1d"
    payload["generated_by"] = "scripts/verify_references.py"
    payload["verified_share"] = result["verified_share"]
    payload["not_found"] = result["not_found"]
    payload["unresolved_transient"] = result["unresolved_transient"]
    payload["unresolved"] = result["unresolved"]
    payload["verified"] = result["verified"]
    return payload


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify references against Crossref/OpenAlex/S2/arXiv."
    )
    parser.add_argument(
        "run_dirs", nargs="*", help="run output directory/directories holding references.bib"
    )
    parser.add_argument("--bib", default=None, help="verify a bare references.bib instead of a run")
    parser.add_argument("--report", default=None, help="where to write the JSON report (single input)")
    parser.add_argument("--report-dir", default=None, help="directory for per-input JSON reports")
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="response cache directory (default: <repo>/.cache/references)",
    )
    parser.add_argument("--no-cache", action="store_true", help="disable the on-disk cache")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--backoff-base", type=float, default=0.5)
    parser.add_argument(
        "--mailto",
        default="",
        help="optional public contact for Crossref/OpenAlex polite pools (never a key)",
    )
    parser.add_argument("--min-verified", type=float, default=0.90)
    parser.add_argument("--soft", action="store_true", help="exit 0 even when references are not found")
    parser.add_argument("--offline", action="store_true", help="report every reference unresolved (smoke only)")
    parser.add_argument("--json", action="store_true", help="also print a machine-readable summary")
    parser.add_argument("--verbose", action="store_true", help="print transport statistics")
    args = parser.parse_args(argv)

    if bool(args.run_dirs) == bool(args.bib):
        print("give either run directories or --bib PATH, not both", file=sys.stderr)
        return 2
    if args.report and len(args.run_dirs) > 1:
        print("--report takes a single input; use --report-dir for several", file=sys.stderr)
        return 2

    config = _configuration(args)
    results: list[dict[str, Any]] = []
    reports_written: list[str] = []
    exit_code = 0

    inputs: list[tuple[str, Path, Path]] = []
    if args.bib:
        bib_path = Path(args.bib)
        inputs.append(("bib:" + str(bib_path), bib_path, bib_path.parent))
    else:
        for run in args.run_dirs:
            run_dir = Path(run)
            inputs.append((str(run_dir), run_dir / "references.bib", run_dir))
    if args.report and len(inputs) == 1:
        inputs = [(label, bib, Path(args.report).parent) for label, bib, _run in inputs]

    for label, bib_path, report_dir in inputs:
        if not bib_path.exists():
            print(f"no bibliography at {bib_path}", file=sys.stderr)
            exit_code = 2
            continue
        references = parse_bibtex(bib_path.read_text(encoding="utf-8", errors="replace"))
        if not references:
            print(f"{bib_path} parsed to zero entries", file=sys.stderr)
            exit_code = 2
            continue
        summary = _verify(references, config, offline=args.offline)
        result = _summarise(summary, label)
        _print_summary(result, verbose=args.verbose)
        results.append(result)
        if args.report:
            report_path = Path(args.report)
        elif args.report_dir:
            report_path = Path(args.report_dir) / (
                (Path(label).name if label.startswith("bib:") is False else "fixture")
                + "."
                + REPORT_NAME
            )
        else:
            report_path = report_dir / REPORT_NAME
        try:
            _write_report(report_path, _report_payload(summary, result, label=label))
            reports_written.append(str(report_path))
        except OSError as exc:
            print(f"could not write {report_path}: {exc}", file=sys.stderr)
            exit_code = 2
        if result["not_found"]:
            exit_code = 1
        if result["verified_share"] < args.min_verified:
            exit_code = 1

    if args.json:
        print(json.dumps({"results": results, "reports": reports_written}, indent=2, default=str))
    if args.soft:
        return 0
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
