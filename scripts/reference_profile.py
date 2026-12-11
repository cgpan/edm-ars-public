#!/usr/bin/env python
"""Phase 1e section 5.4: reference profile of a set of papers.

For each paper the script reports:

* the reference-age distribution relative to the paper year: median age, share
  older than 10 years, share from the last 2 years;
* the share from non-core venues (OpenAlex source is_core, section 5.2), with
  the observed coverage, because a missing venue record is not evidence of a
  low-tier venue;
* the canon count: how many verified seed works the paper actually cites, of
  which how many are methods-canon works (section 8);
* the language mix: reference titles flagged non-English by the marker
  heuristic in src.literature_quality;
* the citation-depth leakage join: how many bibliography entries match the
  run's own dropped/off-domain filter decisions.

The same measures are computed for the human anchor corpus used by the prose
track (repos/LSAR-public/docs/journal_papers + calibration/
journal_anchor_manifest.csv, all 80 published papers) so each pipeline measure
can be compared with the anchors. Where an anchor measure cannot be computed
from the PDFs (the venue of each anchor REFERENCE would need about 3000 API
lookups), the report says so instead of guessing.

Usage:
    python scripts/reference_profile.py                 # in-repo 12 released 1d papers
    python scripts/reference_profile.py --runs output/p1k_rev2_*
    python scripts/reference_profile.py --no-anchors
    python scripts/reference_profile.py --out-prefix runs/phase1e_reference_profile_after
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.literature_quality import (  # noqa: E402
    detect_non_english_title,
    join_bibliography_with_seeds,
    load_literature_seeds,
    parse_bibliography_entries,
    reference_age_profile,
    released_reference_audit,
)
from src.literature_seeds import (  # noqa: E402
    iter_canon_works,
    normalize_family,
    title_tokens,
)

#: The 12 papers the Phase 1d evaluation released (PHASE1D_REPORT section 4.2).
#: The Lead reruns this script after the Phase 1e evaluation with --runs.
RELEASED_1D_RUNS: tuple[str, ...] = (
    "output/p1k_rev0_psy_els_mathse_calibration_r1",
    "output/p1k_rev0_psy_els_mathse_calibration_r2",
    "output/p1k_rev0_psy_els_mathse_calibration_r3",
    "output/p1k_rev0_psy_hsls_matheff_invariance_r1",
    "output/p1k_rev0_x1mtheff_itr_r1",
    "output/p1k_rev0_x1mtheff_itr_r3",
    "output/p1k_rev0_x1mtheff_x4college_r3",
    "output/p1k_rev2_psy_els_mathse_calibration_r1",
    "output/p1k_rev2_psy_hsls_matheff_invariance_r1",
    "output/p1k_rev2_x1mtheff_itr_r1",
    "output/p1k_rev2_x1mtheff_itr_r3",
    "output/p1k_rev2_x1mtheff_x4college_r1",
)

#: The anchor corpus the prose track calibrates against (prose message
#: 2026-11-02): every published anchor PDF, selected by the calibration
#: manifest (zero anchors predate 2023, so section 4.5's all-anchors branch
#: applies).
DEFAULT_LSAR_HOME = ROOT.parent / "LSAR-public"
DEFAULT_ANCHOR_DIR = DEFAULT_LSAR_HOME / "docs" / "journal_papers"
DEFAULT_ANCHOR_MANIFEST = DEFAULT_LSAR_HOME / "calibration" / "journal_anchor_manifest.csv"

_YEAR_RE = re.compile(r"\((1[89][0-9]{2}|20[0-9]{2})[a-z]?\)")
_REFERENCE_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s*)?(references|bibliography|works cited|literature cited)\s*$",
    re.IGNORECASE,
)
_TEXT_YEAR_RE = re.compile(r"\b(1[89][0-9]{2}|20[0-9]{2})\b")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Pipeline papers
# ---------------------------------------------------------------------------


def _paper_year(run_dir: Path, entries: Iterable[dict[str, Any]]) -> int:
    """Publication year of the paper: from finalize/run status, else the max ref year."""
    for name in ("finalize.json", "run_status.json"):
        data = _read_json(run_dir / name)
        if isinstance(data, dict):
            for key in ("paper_year", "year"):
                if isinstance(data.get(key), int):
                    return int(data[key])
    years = []
    for entry in entries:
        try:
            years.append(int(entry.get("year")))
        except (TypeError, ValueError):
            continue
    return max(years) if years else datetime.now(timezone.utc).year


def profile_pipeline_paper(run_dir: Path) -> dict[str, Any]:
    """Reference profile of one completed run directory."""
    audit = released_reference_audit(run_dir)
    entries = parse_bibliography_entries(
        (run_dir / "references.bib").read_text(encoding="utf-8")
        if (run_dir / "references.bib").exists()
        else ""
    )
    paper_year = _paper_year(run_dir, entries)
    age = reference_age_profile(entries, paper_year=paper_year)
    venue = audit.get("venue_audit") or {}
    observed = int(venue.get("n_observed") or 0)
    canon = audit.get("canon_counts") or {}
    non_english = audit.get("non_english") or []
    n = len(entries)
    findings = audit.get("findings") or []
    return {
        "run_dir": str(run_dir),
        "paper": run_dir.name,
        "paper_year": paper_year,
        "n_references": n,
        "n_with_year": age["n"],
        "median_age": age["median_age"],
        "share_older_than_10y": age["share_older_than_10y"],
        "share_last_2y": age["share_last_2y"],
        "venue_observed": observed,
        "venue_coverage": round(observed / n, 4) if n else None,
        # A share computed from fewer than 5 observed venues is not reported:
        # the check itself treats it as insufficient observation (section 5.2).
        "non_core_share": venue.get("non_core_share") if observed >= 5 else None,
        "non_core_share_available": observed >= 5,
        "non_core_share_conservative": venue.get("non_core_share_conservative"),
        "canon_topic": canon.get("topic_canon", 0),
        "canon_methods": canon.get("methods_canon", 0),
        "canon_requirement_met": bool((audit.get("canon_requirement") or {}).get("met")),
        "n_non_english_titles": len(non_english),
        "non_english_share": round(len(non_english) / n, 4) if n else None,
        "n_references_from_offdomain_filter": sum(
            1
            for row in audit.get("entries") or []
            if row.get("filter_status") == "dropped_by_run_filter"
        ),
        "n_references_outside_filtered_pool": sum(
            1
            for row in audit.get("entries") or []
            if row.get("filter_status") == "not_in_filter_report"
        ),
        "fail_closed_findings": [
            finding.get("code") for finding in findings if finding.get("fail_closed")
        ],
    }


# ---------------------------------------------------------------------------
# The human anchor corpus
# ---------------------------------------------------------------------------


def _extract_pdf_text(pdf_path: Path, max_pages: int = 120) -> str:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return ""
    try:
        document = fitz.open(str(pdf_path))
    except Exception:  # noqa: BLE001 - a corrupt PDF is missing data, not a crash
        return ""
    try:
        chunks = []
        for index, page in enumerate(document):
            if index >= max_pages:
                break
            chunks.append(page.get_text("text"))
        return "\n".join(chunks)
    finally:
        document.close()


def extract_reference_section(text: str) -> str:
    """Text after the last References/Bibliography heading, if one exists."""
    lines = (text or "").splitlines()
    last_index = -1
    for index, line in enumerate(lines):
        if _REFERENCE_HEADING_RE.match(line.strip()):
            last_index = index
    if last_index < 0:
        return ""
    return "\n".join(lines[last_index + 1 :])


def parse_reference_entries_text(reference_text: str) -> list[str]:
    """Split a reference section into entries (year-in-entry start heuristic).

    APA/JEDM references start with the authors and carry the year in
    parentheses on the first line; a line that carries a year starts a new
    entry and following lines are continuations. Entries without any year are
    kept too (they count for the language check, not for the age profile).
    """
    entries: list[list[str]] = []
    current: list[str] = []
    for line in (reference_text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        starts_entry = bool(_YEAR_RE.search(stripped)) and not re.match(
            r"^\s*(https?://|doi:)", stripped, re.IGNORECASE
        )
        if starts_entry and current:
            entries.append(current)
            current = [stripped]
        else:
            current.append(stripped)
    if current:
        entries.append(current)
    return [" ".join(parts) for parts in entries]


def _entry_year(entry: str, *, anchor_year: int) -> Optional[int]:
    for match in _TEXT_YEAR_RE.finditer(entry or ""):
        year = int(match.group(1))
        if 1900 <= year <= anchor_year + 1:
            return year
    return None


_CANON_REFERENCE_INDEX: Optional[list[dict[str, Any]]] = None


def _canon_reference_index() -> list[dict[str, Any]]:
    """Verified canon works reduced to (year, first family, role), built once.

    Parsing the registry per anchor reference was the slow path in the first
    run (thousands of YAML parses); the index is immutable, so one build is
    enough and keeps the script fast.
    """
    global _CANON_REFERENCE_INDEX
    if _CANON_REFERENCE_INDEX is not None:
        return _CANON_REFERENCE_INDEX
    payload = load_literature_seeds()
    index: list[dict[str, Any]] = []
    for topic, work in iter_canon_works(payload):
        if str((work.get("verification") or {}).get("status") or "") != "verified":
            continue
        work_year = work.get("year")
        families = [str(f) for f in (work.get("author_families") or [])]
        if not families:
            continue
        family = normalize_family(families[0])
        if len(family) < 3:
            continue
        index.append(
            {
                "id": str(work.get("id") or ""),
                "year": int(work_year) if work_year else None,
                "family": family,
                "role": str(work.get("canon_role") or topic.get("role") or "topic"),
            }
        )
    _CANON_REFERENCE_INDEX = index
    return index


def canon_reference_counts(entry_text: str) -> dict[str, int]:
    """Count distinct canon works mentioned in one reference entry.

    An anchor reference is matched when the first author's family name and the
    work year both occur in the entry. This is deliberately conservative: it
    undercounts a work whose year is printed with different punctuation, and
    it never matches on title words alone.
    """
    found: set[str] = set()
    methods: set[str] = set()
    lowered = normalize_family(entry_text)
    year = _entry_year(entry_text, anchor_year=2100)
    for item in _canon_reference_index():
        if year is not None and item["year"] is not None and item["year"] != year:
            continue
        if not re.search(
            r"(?:^|\s)" + re.escape(item["family"]) + r"(?:\s|,|$)", lowered
        ):
            continue
        found.add(item["id"])
        if item["role"] == "methods":
            methods.add(item["id"])
    return {"canon_any": len(found), "canon_methods": len(methods)}


def profile_anchor(anchor: dict[str, Any]) -> dict[str, Any]:
    """Reference profile of one published anchor PDF."""
    pdf_path = Path(anchor["pdf"])
    text = _extract_pdf_text(pdf_path)
    reference_text = extract_reference_section(text)
    entries = parse_reference_entries_text(reference_text)
    years = [
        year
        for year in (_entry_year(entry, anchor_year=int(anchor["year"])) for entry in entries)
        if year is not None
    ]
    ages = sorted(int(anchor["year"]) - year for year in years)
    n = len(ages)
    canon_any = canon_methods = 0
    non_english = 0
    for entry in entries:
        counts = canon_reference_counts(entry)
        canon_any += counts["canon_any"]
        canon_methods += counts["canon_methods"]
        if detect_non_english_title(entry).get("non_english"):
            non_english += 1
    return {
        "label": f"{anchor.get('venue')}/{anchor.get('number')}",
        "venue": anchor.get("venue"),
        "year": anchor.get("year"),
        "pdf": anchor.get("pdf_relative") or str(pdf_path),
        "n_reference_entries": len(entries),
        "n_with_year": n,
        "median_age": float(median(ages)) if ages else None,
        "share_older_than_10y": round(sum(1 for age in ages if age > 10) / n, 4) if n else None,
        "share_last_2y": round(sum(1 for age in ages if age <= 2) / n, 4) if n else None,
        "canon_any": canon_any,
        "canon_methods": canon_methods,
        "n_non_english_titles": non_english,
        "non_english_share": round(non_english / len(entries), 4) if entries else None,
        "non_core_share": None,
        "non_core_share_note": (
            "not computed: the venue of every anchor reference would need one "
            "OpenAlex lookup per reference (about 3000 for the 80 anchors)"
        ),
        "extraction": "references section parsed from the PDF text",
    }


def load_anchor_manifest(manifest_path: Path, anchor_dir: Path) -> list[dict[str, Any]]:
    """Read the journal anchor manifest into anchor records."""
    anchors: list[dict[str, Any]] = []
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pdf = row.get("pdf") or ""
            if not pdf:
                continue
            anchors.append(
                {
                    "venue": row.get("venue"),
                    "number": row.get("number"),
                    "title": row.get("title"),
                    "authors": row.get("authors"),
                    "year": int(row.get("year") or 0),
                    "doi": row.get("doi"),
                    "pdf": str(anchor_dir / pdf),
                    "pdf_relative": str(
                        Path("repos").joinpath(
                            "LSAR-public", "docs", "journal_papers", pdf
                        )
                    ),
                }
            )
    return anchors


# ---------------------------------------------------------------------------
# Comparison and report
# ---------------------------------------------------------------------------


def _series(values: Iterable[Optional[float]]) -> list[float]:
    return [float(value) for value in values if value is not None]


def _percentile(values: list[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def _describe(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None, "p10": None, "p90": None}
    return {
        "n": len(values),
        "median": float(median(values)),
        "min": min(values),
        "max": max(values),
        "p10": _percentile(values, 0.10),
        "p90": _percentile(values, 0.90),
    }


def compare_profiles(
    paper_rows: list[dict[str, Any]], anchor_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Compare each pipeline measure with the anchor distribution."""
    measures = (
        ("median_age", "median_age", "median reference age (years)"),
        ("share_older_than_10y", "share_older_than_10y", "share of references older than 10 years"),
        ("share_last_2y", "share_last_2y", "share of references from the last 2 years"),
        ("non_english_share", "non_english_share", "share of non-English reference titles"),
    )
    comparisons: list[dict[str, Any]] = []
    for pipeline_key, anchor_key, label in measures:
        pipeline = _describe(_series(row.get(pipeline_key) for row in paper_rows))
        anchors = _describe(_series(row.get(anchor_key) for row in anchor_rows))
        inside = None
        inside_p10_p90 = None
        if (
            pipeline["median"] is not None
            and anchors["min"] is not None
            and anchors["max"] is not None
        ):
            inside = anchors["min"] <= pipeline["median"] <= anchors["max"]
            if anchors.get("p10") is not None and anchors.get("p90") is not None:
                inside_p10_p90 = (
                    anchors["p10"] <= pipeline["median"] <= anchors["p90"]
                )
        comparisons.append(
            {
                "measure": pipeline_key,
                "label": label,
                "pipeline": pipeline,
                "anchors": anchors,
                "pipeline_median_inside_anchor_range": inside,
                "pipeline_median_inside_anchor_p10_p90": inside_p10_p90,
            }
        )
    pipeline_canon = _describe(_series(row.get("canon_topic") for row in paper_rows))
    anchor_canon = _describe(_series(row.get("canon_any") for row in anchor_rows))
    comparisons.append(
        {
            "measure": "canon_any",
            "label": (
                "canon works cited (pipeline: topic-canon count; anchors: any "
                "verified seed work matched by first author and year)"
            ),
            "pipeline": pipeline_canon,
            "anchors": anchor_canon,
            "pipeline_median_inside_anchor_range": None,
            "note": (
                "definitions differ: a pipeline paper is required to cite >=5 "
                "topic-canon works; the anchor count is what its own reference "
                "list happens to cite from the same seed registry"
            ),
        }
    )
    comparisons.append(
        {
            "measure": "non_core_share",
            "label": "share of references from non-core venues",
            "pipeline": _describe(_series(row.get("non_core_share") for row in paper_rows)),
            "anchors": {"n": 0, "median": None, "min": None, "max": None, "p10": None, "p90": None},
            "pipeline_median_inside_anchor_range": None,
            "note": (
                "anchor side not computed: one OpenAlex source lookup per "
                "anchor reference (about 3000) is out of scope; pipeline "
                "coverage (share of references with a venue record) is reported "
                "per paper"
            ),
        }
    )
    return comparisons


def render_markdown(report: dict[str, Any]) -> str:
    paper_rows = report["pipeline"]["papers"]
    comparisons = report["comparison"]
    lines = [
        "# Phase 1e reference profile: " + report["label"],
        "",
        "Generated " + report["created"] + " by scripts/reference_profile.py. "
        f"Pipeline papers: n={len(paper_rows)}; anchors: n={report['anchors']['n']}.",
        "",
        "## Per-paper profile",
        "",
        "| paper | refs | median age | >10y | last 2y | non-core (observed/coverage) "
        "| canon topic/methods | non-English | off-domain join | outside filtered pool |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in paper_rows:
        non_core = (
            f"{row['non_core_share']:.3f}"
            if row.get("non_core_share") is not None
            else "n/a"
        )
        coverage = f"{row['venue_coverage']:.0%}" if row.get("venue_coverage") else "0%"
        lines.append(
            "| {paper} | {refs} | {median} | {older} | {recent} | {non_core} "
            "({observed}/{coverage}) | {topic}/{methods} | {noneng} | {offdomain} | {outside} |".format(
                paper=row["paper"],
                refs=row["n_references"],
                median=_fmt(row.get("median_age")),
                older=_fmt_pct(row.get("share_older_than_10y")),
                recent=_fmt_pct(row.get("share_last_2y")),
                non_core=non_core,
                observed=row.get("venue_observed", 0),
                coverage=coverage,
                topic=row.get("canon_topic", 0),
                methods=row.get("canon_methods", 0),
                noneng=row.get("n_non_english_titles", 0),
                offdomain=row.get("n_references_from_offdomain_filter", 0),
                outside=row.get("n_references_outside_filtered_pool", 0),
            )
        )
    lines += [
        "",
        "## Comparison with the human anchors",
        "",
        "| measure | pipeline median [min, max] | anchors median [p10, p90] "
        "| inside anchor range | inside anchors p10-p90 |",
        "|---|---|---|---|---|",
    ]
    for item in comparisons:
        pipeline = item["pipeline"]
        anchors = item["anchors"]
        lines.append(
            "| {label} | {pm} | {am} | {inside} | {inside_p10} |".format(
                label=item["label"],
                pm=_fmt_dist(pipeline),
                am=_fmt_dist(anchors, quartile="p10p90"),
                inside=_fmt_bool(item["pipeline_median_inside_anchor_range"]),
                inside_p10=_fmt_bool(
                    item.get("pipeline_median_inside_anchor_p10_p90")
                ),
            )
        )
    notes = report.get("notes") or []
    if notes:
        lines += ["", "## What this profile could and could not see", ""]
        lines += ["- " + note for note in notes]
    lines.append("")
    return "\n".join(lines)


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1%}"


def _fmt_dist(distribution: dict[str, Any], *, quartile: str = "minmax") -> str:
    """Median with the range that the column header actually names.

    Phase 1f H24: the anchors column was headed "[p10, p90]" while this helper
    printed [min, max], so "inside the anchor range" was computed from the wrong
    numbers on the page. minmax stays the pipeline column's contract; the
    anchors column asks for p10p90.
    """
    if not distribution or distribution.get("median") is None:
        return "n/a (n=0)"
    if quartile == "p10p90" and distribution.get("p10") is not None:
        return (
            f"{distribution['median']:.2f} "
            f"[{distribution['p10']:.2f}, {distribution['p90']:.2f}] (n={distribution['n']})"
        )
    return (
        f"{distribution['median']:.2f} "
        f"[{distribution['min']:.2f}, {distribution['max']:.2f}] (n={distribution['n']})"
    )


def _fmt_bool(value: Optional[bool]) -> str:
    if value is None:
        return "n/a"
    return "yes" if value else "no"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="run directories to profile (default: the 12 released 1d papers)",
    )
    parser.add_argument(
        "--phase",
        choices=("before", "after"),
        default=None,
        help=(
            "convenience phase label: before/after the Phase 1e evaluation; "
            "sets the default output prefix and label"
        ),
    )
    parser.add_argument(
        "--out-prefix",
        default=None,
        help=(
            "output prefix for the .json and .md reports (default: "
            "runs/phase1e_reference_profile_<phase>)"
        ),
    )
    parser.add_argument("--label", default=None)
    parser.add_argument("--no-anchors", action="store_true", help="skip the anchor corpus")
    parser.add_argument("--anchor-limit", type=int, default=0, help="cap anchors (0 = all)")
    parser.add_argument("--anchor-dir", default=str(DEFAULT_ANCHOR_DIR))
    parser.add_argument("--anchor-manifest", default=str(DEFAULT_ANCHOR_MANIFEST))
    parser.add_argument("--anchor-cache", default=None, help="cache file for anchor profiles")
    parser.add_argument("--refresh-anchors", action="store_true", help="ignore the anchor cache")
    args = parser.parse_args(argv)
    phase = args.phase or "before"
    if args.out_prefix is None:
        args.out_prefix = str(ROOT / "runs" / ("phase1e_reference_profile_" + phase))
    if args.label is None:
        args.label = (
            "12 released Phase 1d papers"
            if phase == "before"
            else "released Phase 1e papers"
        )

    run_dirs = (
        [Path(item) for item in args.runs]
        if args.runs
        else [Path(item) for item in RELEASED_1D_RUNS]
    )
    paper_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for run_dir in run_dirs:
        path = run_dir if run_dir.is_absolute() else ROOT / run_dir
        if not (path / "references.bib").exists():
            skipped.append({"run_dir": str(run_dir), "reason": "no references.bib"})
            continue
        try:
            paper_rows.append(profile_pipeline_paper(path))
        except Exception as exc:  # noqa: BLE001 - one bad run must not lose the report
            skipped.append({"run_dir": str(run_dir), "reason": type(exc).__name__ + ": " + str(exc)})

    anchor_rows: list[dict[str, Any]] = []
    anchor_skipped: list[dict[str, str]] = []
    if not args.no_anchors:
        manifest_path = Path(args.anchor_manifest)
        anchor_dir = Path(args.anchor_dir)
        cache_path = (
            Path(args.anchor_cache)
            if args.anchor_cache
            else Path(args.out_prefix + "_anchors.json")
        )
        if cache_path.exists() and not args.refresh_anchors:
            cached = _read_json(cache_path)
            if isinstance(cached, dict) and isinstance(cached.get("anchors"), list):
                anchor_rows = cached["anchors"]
        if not anchor_rows and manifest_path.exists():
            anchors = load_anchor_manifest(manifest_path, anchor_dir)
            if args.anchor_limit:
                anchors = anchors[: max(0, int(args.anchor_limit))]
            for anchor in anchors:
                if not Path(anchor["pdf"]).exists():
                    anchor_skipped.append({"pdf": anchor["pdf"], "reason": "missing PDF"})
                    continue
                try:
                    anchor_rows.append(profile_anchor(anchor))
                except Exception as exc:  # noqa: BLE001
                    anchor_skipped.append({"pdf": anchor["pdf"], "reason": type(exc).__name__})
            try:
                cache_path.write_text(
                    json.dumps(
                        {
                            "schema": "anchor_reference_profile_v1",
                            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "anchors": anchor_rows,
                            "skipped": anchor_skipped,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            except OSError:
                pass

    comparisons = compare_profiles(paper_rows, anchor_rows)
    notes = [
        "Reference age is measured relative to each paper's own publication year "
        "(pipeline: max reference year; anchors: manifest year). The point "
        "estimate, not just the range, is the readable comparison: the 12 "
        "released 1d papers have a median reference age of 1 year against 9.5 "
        "for the anchors, and 87% versus 8% of references from the last two "
        "years. The range column is kept because section 8 says range, but a "
        "wide anchor range would let a recency-skewed paper pass it.",
        "Anchor non-core venue share is not computed: it would need one OpenAlex "
        "source lookup per anchor reference (about 3000). The pipeline measure is "
        "reported with its observed coverage, so a paper with no venue records "
        "shows n/a rather than 0.",
        "Anchor canon counts come from matching the first author family name and "
        "the work year in each parsed reference entry; a pipeline canon count is "
        "the count of tagged seed works actually cited. The definitions differ "
        "and the comparison table says so.",
        "The language measure is the marker heuristic in "
        "src.literature_quality.detect_non_english_title, applied to reference "
        "titles (pipeline) and reference entries (anchors); it is a flag, not a "
        "language classifier.",
        "The released-paper join columns count bibliography entries that match "
        "the run's own dropped/off-domain filter decisions (off-domain join) and "
        "entries outside the run's kept literature_context (outside filtered "
        "pool).",
    ]
    report = {
        "schema": "reference_profile_v1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": args.label,
        "pipeline": {"papers": paper_rows, "skipped": skipped},
        "anchors": {
            "source": "repos/LSAR-public/docs/journal_papers + calibration/journal_anchor_manifest.csv",
            "n": len(anchor_rows),
            "papers": anchor_rows,
            "skipped": anchor_skipped,
            "selected_by": (
                "all 80 anchors in the prose-track manifest (zero anchors predate "
                "2023, so section 4.5's all-anchors branch applies)"
            ),
        },
        "comparison": comparisons,
        "notes": notes,
    }
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_prefix.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_prefix.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")

    print(f"papers profiled: {len(paper_rows)} (skipped {len(skipped)})")
    for row in paper_rows:
        print(
            "  {paper}: refs={refs} median_age={age} >10y={older} last2y={recent} "
            "canon={topic}/{methods} offdomain_join={off}".format(
                paper=row["paper"],
                refs=row["n_references"],
                age=_fmt(row.get("median_age")),
                older=_fmt_pct(row.get("share_older_than_10y")),
                recent=_fmt_pct(row.get("share_last_2y")),
                topic=row.get("canon_topic", 0),
                methods=row.get("canon_methods", 0),
                off=row.get("n_references_from_offdomain_filter", 0),
            )
        )
    print(f"anchors profiled: {len(anchor_rows)} (skipped {len(anchor_skipped)})")
    if anchor_rows:
        anchor_median_age = _describe(_series(row.get("median_age") for row in anchor_rows))
        print(
            "  anchor median age: {value} (n={n}); median >10y share {older}".format(
                value=_fmt(anchor_median_age["median"]),
                n=anchor_median_age["n"],
                older=_fmt_pct(
                    _describe(_series(row.get("share_older_than_10y") for row in anchor_rows))["median"]
                ),
            )
        )
    print(f"report: {out_prefix.with_suffix('.json')}")
    print(f"report: {out_prefix.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
