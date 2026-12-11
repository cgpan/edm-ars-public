#!/usr/bin/env python
"""Phase 1d fixture recall / false-positive measurement (section 2.1.3-4).

A check may report 0 on a paper only after it has been shown, on a labelled
fixture, to catch the defect it is named after. This script:

1. loads tests/fixtures/p1j_dropout_r1/expected_findings.json (F1-F28, each
   with a check id, page and snippet);
2. runs every deterministic finding producer that exists in src/ on the
   fixture paper directory;
3. matches each deterministic fixture item against the findings (by finding
   code or by the defective span the finding quotes), and reports per-check
   recall plus the items that were missed;
4. if the hand-cleaned copy exists (tests/fixtures/p1j_dropout_r1/clean/), runs
   the same producers on it and reports the false positives each check raises
   on clean text;
5. writes runs/phase1d_fixture_recall.{json,md} and a check-calibration map the
   report and the pipeline can read:
   tests/fixtures/p1j_dropout_r1/check_calibration.json.

Nothing here is a check itself: it measures the checks.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIXTURE = ROOT / "tests" / "fixtures" / "p1j_dropout_r1"
CLEAN = FIXTURE / "clean"


def _norm(text: str) -> str:
    text = str(text or "").lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    text = re.sub(r"[-_*]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _finding_text(finding: dict[str, Any]) -> str:
    parts = [
        finding.get("snippet"),
        finding.get("where"),
        finding.get("message"),
        finding.get("detail"),
        finding.get("key"),
        finding.get("value"),
    ]
    return _norm(" ".join(str(p) for p in parts if p))


def _code(finding: dict[str, Any]) -> str:
    return _norm(finding.get("code") or finding.get("check_id") or "")


def _dir_tex(base: Path) -> Path | None:
    for name in ("paper_clean.tex", "paper.tex"):
        path = base / name
        if path.exists():
            return path
    return None


def _dir_pdf(base: Path) -> Path | None:
    for name in ("paper_clean.pdf", "paper.pdf"):
        path = base / name
        if path.exists():
            return path
    return None


def _tex_text(base: Path) -> str:
    path = _dir_tex(base)
    return path.read_text(encoding="utf-8", errors="replace") if path else ""


# ---------------------------------------------------------------------------
# Producers. Each returns a list of findings; findings are dicts with at least
# a code and a snippet/where quote. A missing module is reported, not fatal:
# the recall table then shows that check as not-yet-measured.
# ---------------------------------------------------------------------------

Producer = tuple[str, Callable[[Path], list[dict[str, Any]]]]


def _as_findings(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        return [f for f in value if isinstance(f, dict)]
    if isinstance(value, dict):
        for key in ("findings", "hits", "items"):
            if isinstance(value.get(key), list):
                return [f for f in value[key] if isinstance(f, dict)]
        # A pdf-integrity style dict: flatten the known defect lists.
        out: list[dict[str, Any]] = []
        for name in (
            "raw_keys",
            "unknown_number_key",
            "undefined_references",
            "undefined_citations",
        ):
            for item in value.get(name) or []:
                out.append({"code": name, "where": str(item)})
        if value.get("placeholder_refs"):
            out.append(
                {
                    "code": "placeholder_refs",
                    "where": f"{value['placeholder_refs']} placeholder reference(s)",
                }
            )
        return out
    return []


def _pdf_integrity(base: Path) -> list[dict[str, Any]]:
    from src.pdf_integrity import check_pdf

    pdf = _dir_pdf(base)
    if pdf is None:
        raise FileNotFoundError(f"no compiled PDF under {base}")
    log = base / "paper.log"
    report = check_pdf(pdf, log_path=log if log.exists() else None)
    return _as_findings(report.to_dict())


def _number_audit(base: Path) -> list[dict[str, Any]]:
    from src.number_audit import audit_numbers

    try:
        return _as_findings(audit_numbers(str(base)))
    except Exception:
        module = importlib.import_module("src.number_audit")
        tex = _tex_text(base)
        if tex and hasattr(module, "audit_tex"):
            return _as_findings(module.audit_tex(tex))
        raise


def _manuscript_checks(base: Path) -> list[dict[str, Any]]:
    from src.manuscript_checks import run_manuscript_checks

    tex = _tex_text(base)
    try:
        return _as_findings(
            run_manuscript_checks(str(base), tex=tex if tex else None)
        )
    except TypeError:
        return _as_findings(run_manuscript_checks(str(base)))


def _figure_checks(base: Path) -> list[dict[str, Any]]:
    """Phase 1e section 3.5: the displays track's PDF-level figure checks."""
    from src.figure_checks import run_figure_checks

    spec = None
    spec_path = base / "research_spec.json"
    if spec_path.exists():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            spec = None
    pdf = _dir_pdf(base)
    try:
        return _as_findings(
            run_figure_checks(
                str(base), spec=spec, pdf_path=str(pdf) if pdf else None
            )
        )
    except TypeError:
        return _as_findings(run_figure_checks(str(base)))


def _release_primary(base: Path) -> list[dict[str, Any]]:
    """Phase 1e section 2.2: the locked spec's primary analysis, if it failed."""
    spec: dict[str, Any] = {}
    spec_path = base / "research_spec.json"
    if spec_path.exists():
        try:
            loaded = json.loads(spec_path.read_text(encoding="utf-8"))
            spec = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            spec = {}
    results: dict[str, Any] = {}
    results_path = base / "results.json"
    if results_path.exists():
        try:
            loaded = json.loads(results_path.read_text(encoding="utf-8"))
            results = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            results = {}
    from src.release import primary_analysis_status

    status = primary_analysis_status(spec, results)
    if not status.get("failed"):
        return []
    return [
        {
            "code": "primary_analysis_failed",
            "severity": "critical",
            "message": status.get("detail") or "the primary analysis failed",
            "where": "research_spec.json",
            "snippet": ", ".join(status.get("missing_keys") or status.get("error_keys") or []),
        }
    ]


def _figure_contract(base: Path) -> list[dict[str, Any]]:
    from src.figure_contract import check_figure_contract

    report = check_figure_contract(str(base))
    return _as_findings(report) + _as_findings(report.get("validation"))


def _methods_checks(base: Path) -> list[dict[str, Any]]:
    from src.methods_checks import run_methods_checks

    try:
        return _as_findings(run_methods_checks(str(base)))
    except Exception:
        # The clean copy is a compile set, not a full run; fall back to the
        # fixture's own artifacts when measuring false positives if the clean
        # directory has no results.json at all.
        if not (base / "results.json").exists():
            raise
        return _as_findings(run_methods_checks(str(FIXTURE))) if base != FIXTURE else []



def _citations_audit(base: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    report = base / "references_verification.json"
    if report.exists():
        from src.citations import audit_verification_report

        findings += _as_findings(audit_verification_report(str(report)))
    bib = base / "references.bib"
    if bib.exists():
        from src.bibliography import audit_bibliography

        findings += _as_findings(audit_bibliography(str(bib)))
    return findings


def _tables_audit(base: Path) -> list[dict[str, Any]]:
    from src.tables import audit_tables

    return _as_findings(audit_tables(str(base)))


def _literature_checks(base: Path) -> list[dict[str, Any]]:
    module = importlib.import_module("src.literature_quality")
    findings: list[dict[str, Any]] = []
    bib = base / "references.bib"
    if bib.exists() and hasattr(module, "audit_references_file"):
        findings += _as_findings(module.audit_references_file(str(bib)))
    return findings


PRODUCERS: tuple[Producer, ...] = (
    ("pdf_integrity", _pdf_integrity),
    ("number_audit", _number_audit),
    ("manuscript_checks", _manuscript_checks),
    ("figure_contract", _figure_contract),
    ("figure_checks", _figure_checks),
    ("release", _release_primary),
    ("methods_checks", _methods_checks),
    ("tables", _tables_audit),
    ("citations", _citations_audit),
    ("literature_quality", _literature_checks),
)


def collect(
    producers: tuple[Producer, ...], base: Path = FIXTURE
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    found: dict[str, list[dict[str, Any]]] = {}
    errors: dict[str, str] = {}
    for name, fn in producers:
        try:
            found[name] = fn(base)
        except Exception as exc:  # noqa: BLE001 - report, do not crash
            found[name] = []
            errors[name] = f"{type(exc).__name__}: {exc}"
    # Check modules write small side files into the directory they read; the
    # fixture must stay exactly the copied artifacts, so remove them there.
    try:
        under_fixture = FIXTURE in base.resolve().parents or base.resolve() == FIXTURE
    except OSError:
        under_fixture = False
    if under_fixture:
        for generated in ("methods_checks.json", "table_audit.json"):
            path = base / generated
            if path.exists():
                path.unlink()
    return found, errors


_GENERIC_TOKENS = {
    "check",
    "audit",
    "finding",
    "mismatch",
    "fix",
    "the",
    "and",
    "for",
    "in",
    "of",
    "on",
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.split(r"[^a-z0-9]+", _norm(text))
        if len(token) >= 3 and token not in _GENERIC_TOKENS
    }


def _item_patterns(item: dict[str, Any]) -> list[str]:
    fm = item.get("fixture_match") or {}
    return [str(fm["pattern"])] if fm.get("pattern") else []


def _code_matches(responsible: str, code: str) -> bool:
    responsible_norm = _norm(responsible).replace(" ", "_")
    code_norm = _norm(code).replace(" ", "_")
    if not responsible_norm or not code_norm:
        return False
    if responsible_norm in code_norm or code_norm in responsible_norm:
        return True
    return bool(_tokens(responsible) & _tokens(code))


CHECK_MAP_PATH = FIXTURE / "check_map.json"


def _check_map() -> dict[str, list[dict[str, str]]]:
    try:
        payload = json.loads(CHECK_MAP_PATH.read_text())
    except (OSError, ValueError):
        return {}
    rows = payload.get("rows")
    return rows if isinstance(rows, dict) else {}


def _accepted_hit(
    row_id: str, producer: str, code: str, mapping: dict[str, list[dict[str, str]]]
) -> bool:
    accepted = mapping.get(row_id)
    if not accepted:
        return False
    for entry in accepted:
        wanted_producer = entry.get("producer", "*")
        if wanted_producer not in ("*", producer):
            continue
        pattern = entry.get("code") or ""
        try:
            if re.search(pattern, code, re.IGNORECASE):
                return True
        except re.error:
            if pattern and pattern.lower() in code.lower():
                return True
    return False


def _match_item(
    row: dict[str, Any], findings: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Does a named check catch this item?

    A hit is credited only when the finding's CODE is the item's responsible
    check (or shares its distinctive vocabulary): a check that fires something
    else on the same page is not the check that catches this defect. A
    span-only near-match is reported separately as plausible-but-uncredited,
    because it cannot be attributed to the named check.
    """
    responsible = str(row.get("responsible_check") or "")
    row_id = str(row.get("id") or "")
    patterns = [re.compile(p, re.IGNORECASE) for p in _item_patterns(row)]
    mapping = _check_map()
    mapped = bool(mapping.get(row_id))
    code_hits: list[str] = []
    span_hits: list[str] = []
    for producer, items in findings.items():
        for finding in items:
            code = _code(finding)
            text = _finding_text(finding)
            label = f"{producer}:{finding.get('code') or '?'}"
            if mapped:
                if _accepted_hit(row_id, producer, str(finding.get("code") or ""), mapping):
                    code_hits.append(label)
                continue
            # No explicit map entry: fall back to a strict code correspondence
            # and report span-only near-matches separately.
            if _code_matches(responsible, code):
                code_hits.append(label)
                continue
            if patterns and text and any(p.search(text) for p in patterns):
                span_hits.append(label)
    return {
        "caught": bool(code_hits),
        "mapped": mapped,
        "hits": (code_hits + span_hits)[:8],
        "credited_by": sorted(set(code_hits))[:4],
        "span_only": sorted(set(span_hits) - set(code_hits))[:4],
    }


def measure(
    producers: tuple[Producer, ...] = PRODUCERS,
) -> dict[str, Any]:
    fixture_items = json.loads((FIXTURE / "expected_findings.json").read_text())
    fixture_findings, fixture_errors = collect(producers, FIXTURE)
    has_clean = bool(_dir_tex(CLEAN)) and (CLEAN / "CHANGES.md").exists()
    clean_items, clean_errors = (
        collect(producers, CLEAN) if has_clean else ({}, {})
    )

    # Expand subitems: each has its own check id and match target (F2a, F5a...).
    rows: list[dict[str, Any]] = []
    for item in fixture_items:
        subitems = item.get("subitems") or []
        if not subitems:
            rows.append(
                {
                    "id": item.get("id"),
                    "name": item.get("title"),
                    "check_class": item.get("check_class"),
                    "status": item.get("status"),
                    "responsible_check": item.get("responsible_check"),
                    "fixture_match": item.get("fixture_match") or {},
                }
            )
            continue
        for index, subitem in enumerate(subitems, start=1):
            rows.append(
                {
                    "id": f"{item.get('id')}.{index}",
                    "name": subitem.get("name"),
                    "check_class": subitem.get("check_class")
                    or item.get("check_class"),
                    "status": item.get("status"),
                    "responsible_check": subitem.get("responsible_check"),
                    "fixture_match": subitem.get("fixture_match") or {},
                }
            )
    per_item: list[dict[str, Any]] = []
    for row in rows:
        matched = _match_item(row, fixture_findings)
        per_item.append(
            {
                "id": row["id"],
                "name": row["name"],
                "check_class": row["check_class"],
                "status": row["status"],
                "responsible_check": row["responsible_check"],
                "caught": matched["caught"],
                "hits": matched["hits"],
                "span_only": matched["span_only"],
            }
        )
    deterministic = [
        row for row in per_item if row["check_class"] == "deterministic"
    ]

    # Per-check recall: a check id is the item's proposed check when the item
    # is deterministic; unresolved deterministic items are misses.
    groups: dict[str, dict[str, Any]] = {}
    for row in per_item:
        if row["check_class"] != "deterministic":
            continue
        key = row["responsible_check"] or "unmapped"
        group = groups.setdefault(key, {"n_items": 0, "n_caught": 0, "missed": []})
        group["n_items"] += 1
        if row["caught"]:
            group["n_caught"] += 1
        else:
            group["missed"].append(row["id"])
    for key, group in groups.items():
        group["recall"] = (
            group["n_caught"] / group["n_items"] if group["n_items"] else None
        )
        group["calibrated"] = group["recall"] == 1.0

    clean_findings: dict[str, list[dict[str, Any]]] = dict(clean_items)

    summary = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "fixture": str(FIXTURE.relative_to(ROOT)),
        "n_items": len(fixture_items),
        "n_rows": len(per_item),
        "n_deterministic": len(deterministic),
        "n_caught": sum(1 for row in deterministic if row["caught"]),
        "n_span_only_deterministic": sum(
            1 for row in deterministic if not row["caught"] and row["span_only"]
        ),
        "producer_errors": fixture_errors,
        "clean_findings_available": has_clean,
        "clean_producer_errors": clean_errors,
        "per_item": per_item,
        "per_check": groups,
        "clean_findings": {
            name: len(items) for name, items in clean_findings.items()
        },
        "clean_finding_samples": {
            name: items[:5] for name, items in clean_findings.items() if items
        },
        "clean_findings_detail": {
            name: items for name, items in clean_findings.items() if items
        },
    }
    return summary


def _markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Phase 1d fixture recall (section 2.1.3)",
        "",
        f"Fixture: {summary['fixture']}",
        f"Items: {summary['n_items']} ({summary['n_deterministic']} deterministic rows)",
        f"Caught: {summary['n_caught']}/{summary['n_deterministic']}"
        f" (span-only, uncredited: {summary.get('n_span_only_deterministic', 0)})",
        f"Clean copy usable for false positives: {summary['clean_findings_available']}",
        f"Generated: {summary['generated']}",
        "",
        "| check id | items | caught | recall | calibrated | missed |",
        "|---|---:|---:|---:|---|---|",
    ]
    for key in sorted(summary["per_check"]):
        group = summary["per_check"][key]
        recall = group["recall"]
        lines.append(
            f"| {key} | {group['n_items']} | {group['n_caught']} | "
            f"{'n/a' if recall is None else f'{recall:.2f}'} | "
            f"{'yes' if group['calibrated'] else 'NO'} | "
            f"{', '.join(group['missed']) or '-'} |"
        )
    lines += [
        "",
        "## Per-item",
        "",
        "| item | class | check | caught | hits | span-only (uncredited) |",
        "|---|---|---|---|---|---|",
    ]
    for row in summary["per_item"]:
        lines.append(
            f"| {row['id']} | {row['check_class']} | {row['responsible_check']} | "
            f"{'yes' if row['caught'] else 'NO'} | {', '.join(row['hits']) or '-'} | "
            f"{', '.join(row.get('span_only') or []) or '-'} |"
        )
    if summary.get("producer_errors"):
        lines += ["", "## Producer errors (check not yet measurable)", ""]
        for name, error in summary["producer_errors"].items():
            lines.append(f"- {name}: {error}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json", default=str(ROOT / "runs" / "phase1d_fixture_recall.json")
    )
    parser.add_argument(
        "--md", default=str(ROOT / "runs" / "phase1d_fixture_recall.md")
    )
    args = parser.parse_args()
    summary = measure()
    Path(args.json).write_text(json.dumps(summary, indent=2))
    Path(args.md).write_text(_markdown(summary))
    calibration = {
        "generated": summary["generated"],
        "fixture": summary["fixture"],
        "n_deterministic": summary["n_deterministic"],
        "checks": {
            key: {
                "n_items": group["n_items"],
                "n_caught": group["n_caught"],
                "recall": group["recall"],
                "calibrated": group["calibrated"],
            }
            for key, group in summary["per_check"].items()
        },
    }
    (FIXTURE / "check_calibration.json").write_text(json.dumps(calibration, indent=2))
    print(json.dumps(summary["per_check"], indent=2))
    print(f"wrote {args.json}, {args.md}, {FIXTURE / 'check_calibration.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
