#!/usr/bin/env python
"""Machine-generated Phase 1d evaluation tables from the run records.

Every number this report prints comes from a file, never from a hand:
- runs/p1k_manifest.json for the design record (arm, spec, regeneration);
- output/<cell>/run_status.json for the stage reached, the release decision
  and its reasons, the released PDF's page count, the finalize record and the
  integrity measurements;
- output/<cell>/lsar_scores.json for the quality score, when it exists;
- runs/phase1d_fixture_recall.json plus the fixture's expected_findings.json
  for the fixture-recall table input.

The script tolerates cells that have not run yet: they appear as not_run, the
outcome table still sums to the number of design cells, and a missing field
prints as an em dash rather than a guessed value.

Usage:
    .venv/bin/python scripts/report_tables.py
    .venv/bin/python scripts/report_tables.py --manifest runs/p1k_manifest.json \
        --out-prefix runs/phase1d_report_tables
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MANIFESTS = (
    "runs/p1k_manifest.json",
    "runs/phase1d_manifest.json",
    "runs/p1j_manifest.json",
)
DEFAULT_FIXTURE_RECALL = "runs/phase1d_fixture_recall.json"

RELEASED = "released"
BLOCKED = "blocked"
NO_MANUSCRIPT = "no_manuscript"
NOT_RUN = "not_run"
MISSING_RECORD = "missing_record"
OUTCOMES = (RELEASED, BLOCKED, NO_MANUSCRIPT, NOT_RUN, MISSING_RECORD)


# ---------------------------------------------------------------------------
# Reading and normalising the records
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _text(value: Any, limit: int = 0) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    if limit and len(text) > limit:
        text = text[: limit - 1] + "\u2026"
    return text


def _int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _dash(value: Any) -> str:
    return "\u2014" if value is None or value == "" else str(value)


def _fmt_float(value: Optional[float], places: int = 2) -> str:
    return "\u2014" if value is None else f"{value:.{places}f}"


def _first_existing(candidates: tuple[str, ...], root: Path = ROOT) -> Path:
    for relative in candidates:
        path = root / relative
        if path.exists():
            return path
    return root / candidates[0]


def _infer_arm(run: dict[str, Any], name: str) -> str:
    arm = run.get("arm")
    if arm:
        return _text(arm)
    match = re.search(r"_(rev\d+)_", name)
    if match:
        return match.group(1)
    lowered = name.lower()
    if "treatment" in lowered:
        return "treatment"
    if "baseline" in lowered:
        return "baseline"
    return "unknown"


def _infer_spec(run: dict[str, Any], name: str) -> str:
    spec = run.get("spec")
    if spec:
        return _text(spec)
    stripped = re.sub(r"^p\d[a-z]_", "", name)
    stripped = re.sub(r"^(?:rev\d+|treatment|baseline)_", "", stripped)
    stripped = re.sub(r"_r\d+$", "", stripped)
    return stripped or name


def _infer_regen(run: dict[str, Any], name: str) -> Optional[int]:
    regen = _int(run.get("regen"))
    if regen is not None:
        return regen
    match = re.search(r"_r(\d+)$", name)
    return int(match.group(1)) if match else None


def _run_dir(run: dict[str, Any]) -> Path:
    raw = run.get("run_dir")
    if isinstance(raw, str) and raw:
        path = Path(raw)
        return path if path.is_absolute() else ROOT / path
    name = _text(run.get("name"))
    return ROOT / "output" / name


def _derive_stage(run_dir: Path) -> str:
    """The last stage the run's own artifacts prove it reached."""
    checkpoint = _read_json(run_dir / "checkpoint.json")
    if isinstance(checkpoint, dict) and checkpoint.get("current_state"):
        state = _text(checkpoint.get("current_state"))
        if state in ("COMPLETED", "INCOMPLETE", "ABORTED"):
            return "VERIFYING" if state != "ABORTED" else _text(
                checkpoint.get("last_stage") or "ABORTED"
            )
        return state
    for artifact, stage in (
        ("run_status.json", "VERIFYING"),
        ("paper.tex", "WRITING"),
        ("review_report.json", "CRITIQUING"),
        ("results.json", "ANALYZING"),
        ("data_report.json", "ENGINEERING"),
        ("research_spec.json", "FORMULATING"),
    ):
        if (run_dir / artifact).exists():
            return stage
    return "not started"


def _classify(
    run: dict[str, Any], status: Any, run_dir: Path
) -> tuple[str, str]:
    """One of OUTCOMES, plus the reason recorded by the run itself."""
    if isinstance(status, dict):
        if status.get("released") is True:
            return RELEASED, ""
        release = status.get("release") or {}
        blocked = release.get("blocked_by") or status.get("blocking_findings") or []
        if isinstance(blocked, str):
            blocked = [blocked]
        reason = (
            ", ".join(_text(item) for item in blocked)
            if blocked
            else _text(status.get("reason"), 240)
        )
        if not (run_dir / "paper.tex").exists():
            return NO_MANUSCRIPT, reason
        return BLOCKED, reason
    released = run.get("released")
    if released is True:
        return RELEASED, _text(run.get("reason"), 240)
    if released is False:
        blocked = run.get("blocked_by") or []
        if isinstance(blocked, str):
            blocked = [blocked]
        reason = (
            ", ".join(_text(item) for item in blocked)
            if blocked
            else _text(run.get("reason"), 240)
        )
        has_manuscript = run.get("has_manuscript")
        if has_manuscript is False:
            return NO_MANUSCRIPT, reason
        if has_manuscript is True or (run_dir / "paper.tex").exists():
            return BLOCKED, reason
        return NO_MANUSCRIPT, reason
    manifest_status = _text(run.get("status")).lower()
    if manifest_status in ("", "pending", "queued", "not_run", "not started", "skipped"):
        return NOT_RUN, "queued, not run yet"
    if not run_dir.is_dir():
        return MISSING_RECORD, "run directory missing"
    checkpoint = _read_json(run_dir / "checkpoint.json")
    if isinstance(checkpoint, dict):
        state = _text(checkpoint.get("current_state")) or "unknown"
        if not (run_dir / "paper.tex").exists():
            return NO_MANUSCRIPT, "run ended in " + state + " with no manuscript"
    return MISSING_RECORD, "ran but no run_status.json (manifest status: " + manifest_status + ")"


def _status_get(status: Any, *keys: str, default: Any = None) -> Any:
    node: Any = status
    for key in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(key)
    return default if node is None else node


def _cell(run: dict[str, Any]) -> dict[str, Any]:
    """One design cell, as recorded by its own artifacts."""
    name = _text(run.get("name"))
    run_dir = _run_dir(run)
    status = _read_json(run_dir / "run_status.json")
    lsar = _read_json(run_dir / "lsar_scores.json")
    outcome, reason = _classify(run, status, run_dir)
    stage = run.get("stage_reached") or _derive_stage(run_dir)
    if isinstance(status, dict) and outcome in (RELEASED, BLOCKED):
        stage = "VERIFYING"

    pages = _int(run.get("pages"))
    if pages is None:
        pages = _int(_status_get(status, "released_pdf", "pages"))
    if pages is None:
        pages = _int(_status_get(status, "pdf_integrity", "pdf_pages"))

    errors_after = _status_get(status, "finalize", "compile", "errors_after")
    if errors_after is None:
        errors_after = _status_get(status, "latex_repair", "errors_after")
    raw_keys = _status_get(status, "pdf_integrity", "raw_key_occurrences")
    placeholder_refs = _status_get(status, "pdf_integrity", "placeholder_refs")
    reference_report = _status_get(status, "reference_verification", default={}) or {}
    verified_share = _float(reference_report.get("verified_share"))
    if verified_share is None:
        # Phase 1c-era run_status.json recorded the raw verification counts
        # under "references" instead of a share.
        legacy = _status_get(status, "references", default={}) or {}
        if isinstance(legacy, dict):
            resolved = _int(legacy.get("resolved")) or 0
            missing = _int(legacy.get("not_found")) or 0
            unresolved = _int(legacy.get("unresolved")) or 0
            total = _int(legacy.get("n")) or (resolved + missing + unresolved)
            if total:
                verified_share = resolved / total
    journal_pass = _status_get(status, "journal_format", "passed")
    release = _status_get(status, "release", default={}) or {}
    signals = release.get("blocked_by") or _status_get(
        status, "blocking_findings", default=[]
    )
    if isinstance(signals, str):
        signals = [signals]

    overall_median = _float(_status_get(lsar, "overall_median")) if lsar else None
    if overall_median is None and lsar:
        overall_median = _float(_status_get(lsar, "median"))

    return {
        "cell": name,
        "arm": _infer_arm(run, name),
        "spec": _infer_spec(run, name),
        "regeneration": _infer_regen(run, name),
        "stage_reached": _text(stage),
        "outcome": outcome,
        "reason": reason,
        "pages": pages,
        "lsar_median": overall_median,
        "lsar_venue": _text(_status_get(lsar, "venue")) if lsar else "",
        "lsar_reviewer": _text(_status_get(lsar, "reviewer_model")) if lsar else "",
        "latex_errors_after": _int(errors_after),
        "raw_keys_in_pdf": _int(raw_keys),
        "placeholder_refs": _int(placeholder_refs),
        "reference_verified_share": verified_share,
        "journal_format_pass": journal_pass if isinstance(journal_pass, bool) else None,
        "blocked_by": [_text(item) for item in signals],
        "produced_inside_verifying": bool(
            _status_get(status, "released_pdf", "produced_inside_verifying")
        ),
        "deterministic_checks": _deterministic_status(status),
        # Section 7 metric: the runtime consistency review's findings split
        # into fixed and logged, per paper.
        "consistency_review": _consistency_summary(status),
        "run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "_status_found": isinstance(status, dict),
    }


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _table(header: list[str], rows: list[list[Any]]) -> dict[str, Any]:
    return {"header": header, "rows": rows}


def _md_table(table: dict[str, Any]) -> str:
    lines = [
        "| " + " | ".join(table["header"]) + " |",
        "|" + "|".join("---" for _ in table["header"]) + "|",
    ]
    for row in table["rows"]:
        lines.append("| " + " | ".join(_text(cell) for cell in row) + " |")
    return "\n".join(lines)


def _outcome_counts(cells: list[dict[str, Any]]) -> OrderedDict[str, int]:
    counts: OrderedDict[str, int] = OrderedDict((name, 0) for name in OUTCOMES)
    for cell in cells:
        counts[cell["outcome"]] = counts.get(cell["outcome"], 0) + 1
    return counts


def _arm_table(cells: list[dict[str, Any]], arms: list[str]) -> tuple[dict[str, Any], bool]:
    counts: dict[str, Counter] = {arm: Counter() for arm in arms}
    for cell in cells:
        arm = cell["arm"]
        if arm not in counts:
            counts[arm] = Counter()
        counts[arm][cell["outcome"]] += 1
    header = ["arm"] + list(OUTCOMES) + ["n"]
    rows = []
    ok = True
    for arm in sorted(counts):
        row = [arm] + [counts[arm][name] for name in OUTCOMES] + [sum(counts[arm].values())]
        if sum(counts[arm].values()) != sum(1 for cell in cells if cell["arm"] == arm):
            ok = False
        rows.append(row)
    totals = ["all"] + [sum(counts[arm][name] for arm in counts) for name in OUTCOMES] + [len(cells)]
    if sum(totals[1:-1]) != len(cells):
        ok = False
    rows.append(totals)
    return _table(header, rows), ok


def _stage_table(cells: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(_text(cell["stage_reached"]) or "unknown" for cell in cells)
    order = [
        "FORMULATING",
        "ENGINEERING",
        "ANALYZING",
        "CRITIQUING",
        "REVISING",
        "WRITING",
        "REVIEWING",
        "VERIFYING",
    ]
    rows = [[stage, counts.get(stage, 0)] for stage in order if counts.get(stage, 0)]
    rows += [[stage, counts[stage]] for stage in sorted(counts) if stage not in order]
    rows.append(["n", len(cells)])
    return _table(["stage reached", "n"], rows)


def _signal_table(cells: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter = Counter()
    for cell in cells:
        for code in cell["blocked_by"]:
            counts[code] += 1
    rows = [[code, counts[code]] for code in sorted(counts)]
    if not rows:
        rows = [["_none_", 0]]
    return _table(["blocking signal", "cells (a cell may list several)"], rows)


def _lsar_table(cells: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    by_arm: dict[str, list[float]] = {}
    for cell in cells:
        if cell["lsar_median"] is not None:
            by_arm.setdefault(cell["arm"], []).append(cell["lsar_median"])
    rows = []
    payload: dict[str, Any] = {}
    for arm in sorted(by_arm):
        values = by_arm[arm]
        row = [
            arm,
            len(values),
            _fmt_float(statistics.median(values), 2),
            _fmt_float(min(values), 2),
            _fmt_float(max(values), 2),
        ]
        rows.append(row)
        payload[arm] = {
            "n": len(values),
            "median_of_medians": round(statistics.median(values), 3),
            "min": min(values),
            "max": max(values),
        }
    if not rows:
        rows = [["_no scores yet_", 0, "\u2014", "\u2014", "\u2014"]]
    return (
        _table(
            ["arm", "papers scored", "median of per-paper medians", "min", "max"],
            rows,
        ),
        payload,
    )


def _consistency_cell_label(review: dict[str, Any]) -> str:
    if not review or not review.get("ran"):
        if review and review.get("truncated"):
            return "not run (review truncated)"
        if review and review.get("error"):
            return "not run (error)"
        return "not run"
    label = str(review.get("n_fixed", 0)) + "/" + str(review.get("n_logged", 0))
    if review.get("truncated"):
        label += " (truncated)"
    return label


def _consistency_summary(status: Any) -> dict[str, Any]:
    review = _status_get(status, "finalize", "consistency_review", default={}) or {}
    if not isinstance(review, dict):
        review = {}
    return {
        "ran": bool(review.get("ran")),
        "truncated": bool(review.get("truncated")),
        "error": review.get("error"),
        "n_findings": _int(review.get("n_findings")) or 0,
        "n_fixed": _int(review.get("n_fixed")) or 0,
        "n_logged": _int(review.get("n_logged")) or 0,
    }


def _per_cell_table(cells: list[dict[str, Any]]) -> dict[str, Any]:
    header = [
        "cell",
        "arm",
        "spec",
        "regen",
        "stage reached",
        "outcome",
        "reason",
        "pages",
        "LSAR median",
        "LaTeX err after",
        "raw keys",
        "\u201c??\u201d",
        "refs verified",
        "journal fmt",
        "consistency fixed/logged",
    ]
    rows = []
    for cell in cells:
        share = cell["reference_verified_share"]
        journal = cell["journal_format_pass"]
        rows.append(
            [
                cell["cell"],
                cell["arm"],
                cell["spec"],
                _dash(cell["regeneration"]),
                cell["stage_reached"],
                cell["outcome"],
                cell["reason"] or "-",
                _dash(cell["pages"]),
                _fmt_float(cell["lsar_median"], 2),
                _dash(cell["latex_errors_after"]),
                _dash(cell["raw_keys_in_pdf"]),
                _dash(cell["placeholder_refs"]),
                "\u2014" if share is None else f"{share:.0%}",
                "\u2014" if journal is None else ("pass" if journal else "fail"),
                _consistency_cell_label(cell.get("consistency_review") or {}),
            ]
        )
    return _table(header, rows)


def _deterministic_status(status: Any) -> dict[str, Any]:
    """What the finalize record says about this cell's deterministic checks.

    A finding from a check whose fixture recall has been measured is a real
    defect (FAIL). A finding from a check with no measured recall is
    UNVALIDATED -- it must never be counted as a pass. A cell with no
    findings is a PASS for the checks that ran; the fixture-level calibration
    column (see _fixture_calibration_summary) says whether the whole check
    battery is calibrated yet.
    """
    checks = _status_get(status, "finalize", "checks", default={}) or {}
    calibration = checks.get("calibration") or {}
    by_code = checks.get("by_code") or {}
    by_code_calibration = calibration.get("by_code") or {}
    failed: list[str] = []
    unvalidated: list[str] = []
    for code in sorted(by_code):
        entry = by_code_calibration.get(code) or {}
        if entry.get("calibrated") is True:
            failed.append(code)
        else:
            unvalidated.append(code)
    if unvalidated:
        label = "UNVALIDATED (" + ", ".join(unvalidated) + ")"
    elif failed:
        label = "FAIL (" + ", ".join(failed) + ")"
    elif checks:
        label = "pass"
    else:
        label = "not recorded"
    return {
        "label": label,
        "failed_calibrated": failed,
        "unvalidated": unvalidated,
        "n_findings": checks.get("n_findings"),
    }


def _fixture_calibration_summary(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """The fixture calibration record, from the first cell's finalize block."""
    for cell in cells:
        recorded = Path(cell.get("run_dir") or "")
        run_dir = recorded if recorded.is_absolute() else ROOT / recorded
        status = _read_json(run_dir / "run_status.json")
        calibration = _status_get(
            status, "finalize", "checks", "calibration", default={}
        )
        if isinstance(calibration, dict) and (
            calibration.get("checks") or calibration.get("available")
        ):
            uncalibrated = calibration.get("uncalibrated_checks") or []
            return {
                "available": True,
                "source": calibration.get("source"),
                "n_checks": calibration.get("n_checks"),
                "n_calibrated": calibration.get("n_calibrated"),
                "uncalibrated_checks": uncalibrated,
                "all_calibrated": not uncalibrated,
                "clean_copy_false_positives": (
                    calibration.get("clean_copy_false_positives") or {}
                ),
            }
    return {
        "available": False,
        "source": None,
        "n_checks": None,
        "n_calibrated": None,
        "uncalibrated_checks": [],
        "all_calibrated": False,
        "clean_copy_false_positives": {},
    }


def _released_table(
    cells: list[dict[str, Any]], calibration: dict[str, Any]
) -> dict[str, Any]:
    released = [cell for cell in cells if cell["outcome"] == RELEASED]
    header = [
        "released paper",
        "pages",
        "PDF produced inside VERIFYING",
        "LaTeX errors after",
        "raw keys",
        "\u201c??\u201d",
        "refs verified",
        "journal format",
        "deterministic checks (calibrated)",
        "fixture checks calibrated",
    ]
    calibration_label = (
        (str(calibration.get("n_calibrated")) + "/" + str(calibration.get("n_checks")))
        if calibration.get("available")
        else "NOT RECORDED"
    )
    rows = []
    for cell in released:
        share = cell["reference_verified_share"]
        journal = cell["journal_format_pass"]
        deterministic = cell.get("deterministic_checks") or {}
        rows.append(
            [
                cell["cell"],
                _dash(cell["pages"]),
                "yes" if cell["produced_inside_verifying"] else "NO",
                _dash(cell["latex_errors_after"]),
                _dash(cell["raw_keys_in_pdf"]),
                _dash(cell["placeholder_refs"]),
                "\u2014" if share is None else f"{share:.0%}",
                "\u2014" if journal is None else ("pass" if journal else "fail"),
                deterministic.get("label") or "not recorded",
                calibration_label,
            ]
        )
    if not rows:
        rows = [
            [
                "_none released_",
                "\u2014", "\u2014", "\u2014", "\u2014", "\u2014", "\u2014", "\u2014",
                "\u2014", calibration_label,
            ]
        ]
    return _table(header, rows)


def _fixture_recall_tables(path: Path) -> dict[str, Any]:
    """The fixture-recall table input: item, class, responsible check, caught."""
    recall = _read_json(path)
    if not isinstance(recall, dict):
        return {
            "available": False,
            "path": str(path),
            "per_check": _table(
                ["check id", "items", "caught", "recall", "calibrated", "missed"],
                [],
            ),
            "per_item": _table(
                ["item", "class", "check", "caught", "status"], []
            ),
            "summary": {},
        }
    per_item = recall.get("per_item") or []
    grouped: dict[str, dict[str, Any]] = {}
    item_rows: list[list[Any]] = []
    for item in per_item:
        if not isinstance(item, dict):
            continue
        check = _text(item.get("responsible_check") or "?")
        entry = grouped.setdefault(
            check, {"items": 0, "caught": 0, "missed": []}
        )
        entry["items"] += 1
        if item.get("caught"):
            entry["caught"] += 1
        elif item.get("check_class") == "deterministic":
            entry["missed"].append(_text(item.get("id")))
        item_rows.append(
            [
                _text(item.get("id")),
                _text(item.get("check_class")),
                check,
                "yes" if item.get("caught") else "NO",
                _text(item.get("status")),
            ]
        )
    # scripts/fixture_recall.py writes the authoritative per-check record,
    # including the calibrated flag. Compute it from the per-item rows only
    # when that record is absent (an older recall file).
    per_check = recall.get("per_check")
    check_rows = []
    if isinstance(per_check, dict) and per_check:
        for check in sorted(per_check):
            entry = per_check[check] if isinstance(per_check[check], dict) else {}
            calibrated = entry.get("calibrated")
            n_items = _int(entry.get("n_items"))
            n_caught = _int(entry.get("n_caught"))
            check_rows.append(
                [
                    check,
                    n_items if n_items is not None else "—",
                    n_caught if n_caught is not None else "—",
                    _fmt_float(_float(entry.get("recall")), 2),
                    "yes" if calibrated is True else "NO (UNVALIDATED)",
                    ", ".join(_text(item) for item in entry.get("missed") or [])
                    or "-",
                ]
            )
    else:
        for check in sorted(grouped):
            entry = grouped[check]
            recall_value = (
                entry["caught"] / entry["items"] if entry["items"] else 0.0
            )
            check_rows.append(
                [
                    check,
                    entry["items"],
                    entry["caught"],
                    f"{recall_value:.2f}",
                    "not recorded",
                    ", ".join(entry["missed"]) or "-",
                ]
            )
    uncalibrated = sorted(
        check
        for check in (per_check or {})
        if isinstance((per_check or {}).get(check), dict)
        and (per_check or {}).get(check, {}).get("calibrated") is not True
    )
    summary = {
        "path": str(path),
        "fixture": recall.get("fixture"),
        "n_items": recall.get("n_items"),
        "n_deterministic": recall.get("n_deterministic"),
        "n_caught": recall.get("n_caught"),
        "n_span_only_deterministic": recall.get("n_span_only_deterministic"),
        "clean_copy_available": recall.get("clean_findings_available"),
        "producer_errors": recall.get("producer_errors") or {},
        "n_checks": len(check_rows),
        "n_calibrated": sum(1 for row in check_rows if row[4] == "yes"),
        "uncalibrated_checks": uncalibrated,
        "clean_copy_false_positives": recall.get("clean_findings") or {},
    }
    return {
        "available": True,
        "path": str(path),
        "summary": summary,
        "per_check": _table(
            ["check id", "items", "caught", "recall", "calibrated", "missed"],
            check_rows,
        ),
        "per_item": _table(
            ["item", "class", "check", "caught", "status"], item_rows
        ),
    }


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def build_report(manifest_path: Path, fixture_path: Path) -> dict[str, Any]:
    payload = _read_json(manifest_path)
    if not isinstance(payload, dict):
        raise SystemExit(
            "manifest not found or unreadable: " + str(manifest_path)
        )
    runs = payload.get("runs") or []
    cells = [_cell(run) for run in runs if isinstance(run, dict)]
    outcomes = _outcome_counts(cells)
    arm_table, arm_sums_ok = _arm_table(cells, payload.get("arms") or [])
    lsar_table, lsar_payload = _lsar_table(cells)
    calibration = _fixture_calibration_summary(cells)
    tables = {
        "outcomes": _table(
            ["outcome", "n", "share"],
            [
                [name, outcomes[name], f"{outcomes[name] / len(cells):.2f}" if cells else "0.00"]
                for name in OUTCOMES
            ]
            + [["n", len(cells), "1.00" if cells else "0.00"]],
        ),
        "outcomes_by_arm": arm_table,
        "stage_reached": _stage_table(cells),
        "blocking_signals": _signal_table(cells),
        "per_cell": _per_cell_table(cells),
        "released_integrity": _released_table(cells, calibration),
        "lsar_by_arm": lsar_table,
    }
    fixture = _fixture_recall_tables(fixture_path)
    released = [cell for cell in cells if cell["outcome"] == RELEASED]
    released_deterministic_clean = bool(released) and all(
        not (cell.get("deterministic_checks") or {}).get("failed_calibrated")
        and not (cell.get("deterministic_checks") or {}).get("unvalidated")
        and (cell.get("deterministic_checks") or {}).get("label") == "pass"
        for cell in released
    )
    sums = {
        "n_cells": len(cells),
        "outcome_sum": sum(outcomes.values()),
        "outcome_sums_to_n": sum(outcomes.values()) == len(cells),
        "arm_sums_to_n": arm_sums_ok,
        "fixture_recall_available": bool(fixture.get("available")),
        "fixture_checks_calibrated": bool(calibration.get("all_calibrated")),
        "n_fixture_checks_calibrated": calibration.get("n_calibrated"),
        "n_fixture_checks": calibration.get("n_checks"),
        "released_checks_clean_on_calibrated": released_deterministic_clean,
        # The section 8 exit criterion: a released paper passes every
        # deterministic check, each with recall 1.0 on the fixture. Checks
        # whose recall has not been measured (calibrated=false) are
        # UNVALIDATED and cannot contribute to this being met.
        "exit_criterion_deterministic_checks_met": bool(
            released_deterministic_clean
            and calibration.get("all_calibrated")
        ),
    }
    return {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": str(manifest_path),
        "manifest_phase": payload.get("phase"),
        "design_cells": payload.get("design_cells") or payload.get("n_cells"),
        "n_cells_recorded": len(cells),
        "n_cells": len(cells),
        "arms": payload.get("arms") or {},
        "cells": cells,
        "tables": tables,
        "fixture_recall": fixture,
        "sums": sums,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 1d report tables (generated)",
        "",
        "Generated " + report["generated"] + " by scripts/report_tables.py.",
        "Manifest: " + report["manifest"] + ".",
        "Cells recorded: " + str(report["n_cells_recorded"])
        + ("" if report.get("design_cells") is None else " of design " + str(report["design_cells"]))
        + ".",
        "",
        "No number here was typed by hand: each comes from the run's own",
        "run_status.json, lsar_scores.json, or the manifest.",
        "",
        "## Yield: outcomes",
        "",
        _md_table(report["tables"]["outcomes"]),
        "",
        "## Outcomes by arm",
        "",
        _md_table(report["tables"]["outcomes_by_arm"]),
        "",
        "## Stage reached",
        "",
        _md_table(report["tables"]["stage_reached"]),
        "",
        "## Signals that blocked a cell",
        "",
        _md_table(report["tables"]["blocking_signals"]),
        "",
        "## Per-cell table",
        "",
        _md_table(report["tables"]["per_cell"]),
        "",
        "## Released papers: integrity (measured on the pipeline's own PDF)",
        "",
        "A deterministic check counts toward a pass only when its recall on the",
        "labelled fixture has been measured. A finding from an unmeasured check",
        "is printed as UNVALIDATED and never as a pass.",
        "",
        _md_table(report["tables"]["released_integrity"]),
        "",
        "## LSAR quality (advisory, not a release gate)",
        "",
        _md_table(report["tables"]["lsar_by_arm"]),
        "",
        "## Fixture recall (table input, section 2.1.3)",
        "",
    ]
    fixture = report["fixture_recall"]
    summary = fixture.get("summary") or {}
    if fixture.get("available"):
        lines += [
            "Fixture: " + _text(summary.get("fixture")) + ".",
            "Items: " + _dash(summary.get("n_items"))
            + "; deterministic rows: " + _dash(summary.get("n_deterministic"))
            + "; caught: " + _dash(summary.get("n_caught"))
            + "; span-only, uncredited: "
            + _dash(summary.get("n_span_only_deterministic")) + ".",
            "Clean copy available for false positives: "
            + _dash(summary.get("clean_copy_available")) + ".",
            "",
            "A check with calibrated NO has no measured recall on the fixture;",
            "its results are UNVALIDATED and are not counted as passes.",
            "",
            _md_table(fixture["per_check"]),
            "",
            "### Per-item input",
            "",
            _md_table(fixture["per_item"]),
        ]
        if summary.get("producer_errors"):
            lines += [
                "",
                "Producer errors: " + _text(json.dumps(summary["producer_errors"])),
            ]
    else:
        lines.append(
            "No fixture-recall record at " + str(fixture.get("path")) + " yet."
        )
    lines += [
        "",
        "## Sums",
        "",
        "| check | value |",
        "|---|---|",
        "| outcome table sums to n | " + str(report["sums"]["outcome_sums_to_n"]) + " |",
        "| per-arm outcome rows sum to n | " + str(report["sums"]["arm_sums_to_n"]) + " |",
        "| n cells | " + str(report["sums"]["n_cells"]) + " |",
        "| fixture checks calibrated | "
        + _dash(report["sums"].get("n_fixture_checks_calibrated"))
        + " of "
        + _dash(report["sums"].get("n_fixture_checks"))
        + " |",
        "| exit criterion: every deterministic check calibrated | "
        + str(report["sums"].get("exit_criterion_deterministic_checks_met"))
        + " |",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=None,
        help="run manifest (default: first of " + ", ".join(DEFAULT_MANIFESTS) + ")",
    )
    parser.add_argument(
        "--fixture-recall",
        default=None,
        help="fixture recall JSON (default: " + DEFAULT_FIXTURE_RECALL + ")",
    )
    parser.add_argument(
        "--out-prefix",
        default="runs/phase1d_report_tables",
        help="write <prefix>.md and <prefix>.json here",
    )
    args = parser.parse_args(argv)

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else _first_existing(DEFAULT_MANIFESTS)
    )
    fixture_path = (
        Path(args.fixture_recall)
        if args.fixture_recall
        else _first_existing((DEFAULT_FIXTURE_RECALL,))
    )
    report = build_report(manifest_path, fixture_path)
    markdown = render_markdown(report)

    prefix = Path(args.out_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    markdown_path = prefix.with_suffix(".md")
    json_path = prefix.with_suffix(".json")
    markdown_path.write_text(markdown + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )

    print(f"cells: {report['n_cells']}")
    for name, count in _outcome_counts(report["cells"]).items():
        print(f"  {name}: {count}")
    print(
        "  outcome table sums to n: "
        + ("yes" if report["sums"]["outcome_sums_to_n"] else "NO")
    )
    print("wrote " + str(markdown_path))
    print("wrote " + str(json_path))
    return 0 if report["sums"]["outcome_sums_to_n"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
