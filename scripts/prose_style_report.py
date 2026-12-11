"""Phase 1f section 8.2/5.3/5.4/5.5: the prose-profile evidence file.

Writes runs/phase1f_prose_profile.json, the machine-readable prose evidence the
report generator reads. One row per released paper:

* before/after composite, both measured on PDF text (the detector is calibrated
  and validated on PDFs; the released paper's own PDF is the "after" text);
* the strong patterns still above twice their anchor P90 (section 5.4);
* the held-out patterns (h08, h12, h13, h15, h18) before and after (5.5), by
  COUNT -- the E5 comparison since decision E (PHASE1J_PLAN.md section 8.4) --
  with the per-1,000 rates reported beside the counts;
* the 'rather than' substitutes (instead of, as opposed to) counted alongside
  it (5.5);
* what the style pass did: ran / rolled back / accepted rewrites / accepted
  rewrites missing from the release / targeted-repair attempts, accepts,
  per-pattern removal rates and rejection reasons;
* detector_holds: composite <= anchor P90 and no strong pattern over 2x P90 and
  every held-out pattern's count no higher than before.

Source of papers:
  * runs/p1f_manifest.json (the batch manifest) when it exists -- the report
    path;
  * otherwise the replay-bench evidence under work/prose-checks/results/, so
    the file exists before the batch and is regenerated from the manifest once
    the batch has run.

Usage::

    ./.venv/bin/python scripts/prose_style_report.py                  # auto
    ./.venv/bin/python scripts/prose_style_report.py --phase batch
    ./.venv/bin/python scripts/prose_style_report.py --phase replay
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

from src import prose_style  # noqa: E402

CALIBRATION_PATH = Path("runs/phase1g_detector_calibration.json")
HELDOUT_PATH = Path("runs/phase1g_heldout_patterns.json")
MANIFEST_PATH = Path("runs/p1f_manifest.json")
BENCH_RESULTS = Path("work/prose-checks/results")
OUT_JSON = Path("runs/phase1g_prose_profile.json")
OUT_MD = BENCH_RESULTS / "phase1g_prose_profile.md"
BEFORE_AFTER_JSON = Path("runs/phase1g_style_before_after_1f.json")
BEFORE_AFTER_MD = Path("runs/phase1g_style_before_after_1f.md")
OLD_PROFILE = Path("runs/phase1f_prose_profile.json")
WRITER_RENDER_CACHE = Path(".cache") / "phase1g_writer_render"
PDFLATEX = shutil.which("pdflatex") or "/opt/homebrew/bin/pdflatex"


def _held_out_ids() -> list[str]:
    """The frozen held-out patterns (Phase 1g section 6.4).

    The freeze file is the authority; before it exists (unit tests / first
    run) the detector module's frozen constant is used.
    """
    payload = _read_json(HELDOUT_PATH)
    ids = (payload or {}).get("pattern_ids") if isinstance(payload, dict) else None
    if isinstance(ids, list) and ids:
        return [str(item) for item in ids]
    return list(prose_style.HELD_OUT_PATTERN_IDS)


def _medium_note(before_medium: str) -> dict[str, str]:
    return {
        "before": before_medium,
        "after": "paper.pdf (released PDF text)",
        "measurement": (
            "one text medium (PDF); headings scored from the PDF section "
            "structure; display floats (tables and figures) and the reference "
            "list excluded from the prose patterns (Phase 1g section 6.2)"
        ),
    }


def _strong_ids() -> list[str]:
    return list(prose_style.STRONG_PATTERN_IDS)


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _profile_pdf(path: Path) -> dict[str, Any]:
    extracted = prose_style.extract_pdf(str(path))
    return prose_style.paper_profile(
        extracted["text"],
        sections=extracted["sections"],
        label=path.parent.name,
    )


def _diagnostic_was_overwritten(run_dir: Path) -> bool:
    """True when the finalize rollback recompiled and overwrote the diagnostic.

    The compile-repair fallback recompiles after restoring the pre-consistency
    source; _compile_release then saves the earlier render as
    paper_diagnostic.pdf, so the on-disk diagnostic is the pre-rollback render,
    not the Writer-stage render (I11).
    """
    finalize = _read_json(run_dir / "finalize.json") or {}
    steps = (
        ((finalize.get("transforms") or {}).get("steps") or [])
        if isinstance(finalize, dict)
        else []
    )
    return any(
        isinstance(step, dict)
        and step.get("step") == "consistency_rollback"
        and step.get("changed")
        for step in steps
    )


def _writer_stage_pdf(run_dir: Path) -> tuple[Path, str]:
    """The Writer-stage render PDF for a cell (Phase 1g section 6.2).

    The instruction names paper_diagnostic.pdf.  That file is the pre-finalize
    render for every cell whose release compile needed no rollback, but I11's
    compile-repair fallback recompiles after restoring the pre-consistency
    source and OVERWRITES paper_diagnostic.pdf with the pre-rollback render.
    For those cells the Writer-stage render is rebuilt from
    paper_writer_stage.tex (the source snapshot finalize takes before any of its
    edits) with one deterministic pdflatex run, cached under .cache/.

    Returns (pdf_path, medium_label).  A rebuild that cannot produce a PDF
    RAISES: the caller records an unknown, never a silent paper.pdf substitute.
    """
    diagnostic = run_dir / "paper_diagnostic.pdf"
    if diagnostic.is_file() and not _diagnostic_was_overwritten(run_dir):
        return diagnostic, "paper_diagnostic.pdf (Writer-stage render, PDF text)"
    source = run_dir / "paper_writer_stage.tex"
    if not source.is_file():
        raise FileNotFoundError(
            "no Writer-stage source to rebuild the before PDF: " + str(source)
        )
    cache = WRITER_RENDER_CACHE / (run_dir.name + ".pdf")
    if cache.is_file() and cache.stat().st_mtime >= source.stat().st_mtime:
        return cache, (
            "paper_writer_stage.tex rebuilt to PDF (cached; the on-disk "
            "paper_diagnostic.pdf is the pre-rollback render)"
        )
    if not shutil.which(PDFLATEX):
        raise FileNotFoundError("pdflatex not found; cannot rebuild the Writer-stage PDF")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="p1g_writer_render_") as tmp:
        work = Path(tmp)
        for name in ("numbers.tex", "references.bib", "paper.bbl"):
            candidate = run_dir / name
            if candidate.is_file():
                shutil.copy(candidate, work / name)
        shutil.copy(source, work / "paper.tex")
        for _round in range(2):
            subprocess.run(
                [PDFLATEX, "-interaction=nonstopmode", "paper.tex"],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=300,
            )
            produced = work / "paper.pdf"
            if not produced.is_file():
                continue
        produced = work / "paper.pdf"
        if not produced.is_file():
            raise RuntimeError("Writer-stage render failed for " + run_dir.name)
        shutil.copy(produced, cache)
    return cache, (
        "paper_writer_stage.tex rebuilt to PDF (the on-disk "
        "paper_diagnostic.pdf is the pre-rollback render)"
    )


def _recorded_pattern_count(entry: Any) -> int:
    """The integer occurrence count recorded for one pattern (decision E)."""
    if not isinstance(entry, dict):
        return 0
    count = entry.get("count")
    if isinstance(count, (int, float)) and not isinstance(count, bool):
        return int(round(float(count)))
    return 0


def _e5_conditions(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    calibration: dict[str, Any],
    held_out_ids: Sequence[str],
) -> dict[str, Any]:
    """Phase 1g section 6.5: the three E5 conditions for one paper.

    1. composite <= the anchors' P90 composite;
    2. no strong pattern (the contrast family included) above twice its P90;
    3. every held-out pattern's COUNT after any step after the Writer is no
       higher than its count before that step. Phase 1j decision E
       (PHASE1J_PLAN.md section 8.4) moved this comparison from the rate per
       1,000 words to the count: a step that shortens the paper would otherwise
       make an untouched pattern look as if it rose, while a step that adds the
       pattern still fails. The per-1,000 rates are still reported beside the
       counts.
    """
    after_score = prose_style.composite_style_score(after, calibration)
    composite_ok = bool(after_score.get("at_or_below_anchors_p90"))
    strong = _strong_over(after, calibration)
    held_out: dict[str, Any] = {}
    for pattern_id in held_out_ids:
        before_pattern = (before.get("patterns") or {}).get(pattern_id) or {}
        after_pattern = (after.get("patterns") or {}).get(pattern_id) or {}
        before_count = _recorded_pattern_count(before_pattern)
        after_count = _recorded_pattern_count(after_pattern)
        before_rate = float(before_pattern.get("rate_per_1000", 0.0) or 0.0)
        after_rate = float(after_pattern.get("rate_per_1000", 0.0) or 0.0)
        held_out[pattern_id] = {
            "before_count": before_count,
            "after_count": after_count,
            "delta_count": after_count - before_count,
            "before_per_1000": round(before_rate, 4),
            "after_per_1000": round(after_rate, 4),
            "delta": round(after_rate - before_rate, 4),
            "pass": after_count <= before_count,
        }
    held_out_ok = all(item["pass"] for item in held_out.values())
    return {
        "composite": {
            "value": after_score.get("composite"),
            "anchors_p90": after_score.get("anchors_p90_composite"),
            "pass": composite_ok,
        },
        "strong_patterns": {
            "violations": strong,
            "pass": not strong,
        },
        "held_out_patterns": {
            "patterns": held_out,
            "pass": held_out_ok,
        },
        "pass": bool(composite_ok and not strong and held_out_ok),
    }


def _strong_over(profile: dict[str, Any], calibration: dict[str, Any]) -> list[dict[str, Any]]:
    over: list[dict[str, Any]] = []
    for pattern_id in prose_style.STRONG_PATTERN_IDS:
        p90 = float(
            ((calibration.get("patterns") or {}).get(pattern_id) or {}).get(
                "p90_per_1000", 0.0
            )
        )
        entry = profile["patterns"].get(pattern_id) or {}
        rate = float(entry.get("rate_per_1000") or 0.0)
        if p90 > 0 and rate > 2.0 * p90:
            over.append(
                {
                    "pattern": pattern_id,
                    "count": int(entry.get("count") or 0),
                    "rate_per_1000": round(rate, 4),
                    "p90_per_1000": round(p90, 4),
                    "ratio": round(rate / p90, 4),
                }
            )
    return over


def _held_out(profile: dict[str, Any], held_out_ids: Sequence[str]) -> dict[str, float]:
    """Held-out pattern rates per 1,000 words, beside the counts (decision E)."""
    return {
        key: round(float(profile["patterns"][key]["rate_per_1000"]), 4)
        for key in held_out_ids
    }


def _held_out_counts(profile: dict[str, Any], held_out_ids: Sequence[str]) -> dict[str, int]:
    """Held-out pattern counts: the E5 comparison's unit (decision E)."""
    patterns = (profile or {}).get("patterns") or {}
    return {key: _recorded_pattern_count(patterns.get(key)) for key in held_out_ids}


def _accepted_missing(record: dict[str, Any], released_source: str) -> int:
    """Accepted paragraph rewrites not in the released source (targeted-aware)."""
    normalized = " ".join(released_source.split())
    targeted = record.get("targeted_repair") or {}
    superseded = {
        int(item.get("element_index"))
        for item in (targeted.get("sentences") or [])
        if item.get("accepted") and item.get("element_index") is not None
    }
    missing = 0
    for paragraph in record.get("paragraphs") or []:
        if not paragraph.get("accepted"):
            continue
        text = " ".join(str(paragraph.get("after") or "").split())
        if text and text in normalized:
            continue
        if int(paragraph.get("element_index") or -1) in superseded:
            continue
        missing += 1
    return missing


def _targeted_summary(record: dict[str, Any]) -> dict[str, Any]:
    targeted = record.get("targeted_repair") or {}
    patterns = targeted.get("patterns") or {}
    attempts = sum(int((entry or {}).get("attempts") or 0) for entry in patterns.values())
    accepts = sum(int((entry or {}).get("accepted") or 0) for entry in patterns.values())
    removal_rates = [
        float((entry or {}).get("removal_rate"))
        for entry in patterns.values()
        if (entry or {}).get("removal_rate") is not None
    ]
    rejections: list[dict[str, str]] = []
    for pattern_id, entry in patterns.items():
        for reason in (entry or {}).get("rejections") or []:
            rejections.append({"pattern": pattern_id, "reason": str(reason)[:240]})
    return {
        "attempts": attempts,
        "accepts": accepts,
        "removal_rate": (
            round(sum(removal_rates) / len(removal_rates), 4)
            if removal_rates
            else "not measured: no triggered strong pattern produced a measurable rate change"
        ),
        "rejections": rejections,
        "per_pattern": {
            pattern_id: {
                "attempts": int((entry or {}).get("attempts") or 0),
                "accepts": int((entry or {}).get("accepted") or 0),
                "removal_rate": (entry or {}).get("removal_rate"),
                "rate_before_per_1000": (entry or {}).get(
                    "paper_rate_before_per_1000"
                ),
                "rate_after_per_1000": (entry or {}).get(
                    "paper_rate_after_per_1000"
                ),
                "rejections": list((entry or {}).get("rejections") or []),
            }
            for pattern_id, entry in patterns.items()
        },
    }


def _subset_counts(profile: dict[str, Any]) -> dict[str, int]:
    return {
        "instead_of": int(profile.get("substitute_counts", {}).get("instead_of", 0)),
        "as_opposed_to": int(
            profile.get("substitute_counts", {}).get("as_opposed_to", 0)
        ),
        "rather_than": int(profile["patterns"]["t_rather_than"]["count"]),
    }


def _contrast_family_row(
    before: dict[str, Any],
    after: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, Any]:
    """Section 6.3: the family rate per paper, per member, vs the anchors P90."""
    p90 = float(
        ((calibration.get("patterns") or {}).get("t_contrast_family") or {}).get(
            "p90_per_1000", 0.0
        )
    )

    def side(profile: dict[str, Any]) -> dict[str, Any]:
        entry = (profile.get("patterns") or {}).get("t_contrast_family") or {}
        detail = profile.get("contrast_family") or {}
        return {
            "count": int(entry.get("count") or 0),
            "rate_per_1000": round(float(entry.get("rate_per_1000") or 0.0), 4),
            "member_counts": detail.get("members") or {},
        }

    return {
        "p90_per_1000": p90,
        "before": side(before),
        "after": side(after),
        "within_anchors_p90": float(
            ((after.get("patterns") or {}).get("t_contrast_family") or {}).get(
                "rate_per_1000", 0.0
            )
        )
        <= p90,
    }


def _paper_row_batch(
    cell: dict[str, Any],
    calibration: dict[str, Any],
    *,
    held_out_ids: Sequence[str],
    old_rows: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    run_dir = Path(str(cell.get("run_dir") or ""))
    released_pdf = run_dir / "paper.pdf"
    released_source = ""
    try:
        released_source = (run_dir / "paper.tex").read_text(encoding="utf-8")
    except OSError:
        pass
    record = _read_json(run_dir / "style_pass.json") or {}
    row: dict[str, Any] = {
        "cell": str(cell.get("name") or run_dir.name),
        "arm": str(cell.get("arm") or ""),
        "family": str(cell.get("family") or "dev"),
        "style_pass_ran": bool(record.get("ran")),
        "rolled_back": bool(record.get("rolled_back")),
        "accepted_rewrites": int(record.get("n_rewrites_accepted") or 0),
        "accepted_missing_from_release": _accepted_missing(record, released_source),
        "targeted_repair": _targeted_summary(record),
    }
    if not released_pdf.is_file():
        row["e5"] = {"pass": False, "error": "released paper.pdf missing"}
        row["detector_holds"] = False
        return row
    after = _profile_pdf(released_pdf)
    before_pdf, before_medium = _writer_stage_pdf(run_dir)
    before = _profile_pdf(before_pdf)
    before_score = prose_style.composite_style_score(before, calibration)
    after_score = prose_style.composite_style_score(after, calibration)
    conditions = _e5_conditions(
        before, after, calibration=calibration, held_out_ids=held_out_ids
    )
    row.update(
        {
            "medium": _medium_note(before_medium),
            "before_words": before.get("n_words"),
            "after_words": after.get("n_words"),
            "composite_before": before_score.get("composite"),
            "composite_after": after_score.get("composite"),
            "composite_before_measured_on": before_medium,
            "composite_after_measured_on": "paper.pdf (released PDF text)",
            "composite_at_or_below_anchor_p90": conditions["composite"]["pass"],
            "strong_patterns_over_2x_p90": conditions["strong_patterns"]["violations"],
            "held_out_patterns_before_per_1000": _held_out(before, held_out_ids),
            "held_out_patterns_after_per_1000": _held_out(after, held_out_ids),
            "held_out_patterns_before_counts": _held_out_counts(before, held_out_ids),
            "held_out_patterns_after_counts": _held_out_counts(after, held_out_ids),
            "contrast_family": _contrast_family_row(before, after, calibration),
            "e5": conditions,
            "detector_holds": conditions["pass"],
        }
    )
    old = (old_rows or {}).get(row["cell"]) or {}
    row["old_numbers"] = {
        "composite_before_tex": old.get("composite_before"),
        "composite_after_pdf": old.get("composite_after"),
        "accepted_missing_from_release": old.get("accepted_missing_from_release"),
    }
    return row


def _held_out_from_rates(
    rates: dict[str, Any], held_out_ids: Sequence[str]
) -> dict[str, float] | str:
    """Held-out rates from a pre-pass rate map.

    Legacy rate reader, kept for old records. The E5 condition itself is
    _e5_conditions, which compares counts (decision E).
    """
    out: dict[str, float] = {}
    for key in held_out_ids:
        entry = rates.get(key)
        if not isinstance(entry, dict):
            return "not measured: held-out pattern missing from the pre-pass rates"
        out[key] = round(float(entry.get("rate_per_1000") or 0.0), 4)
    return out


def _held_out_not_higher(
    before: Any, after: dict[str, float], held_out_ids: Sequence[str]
) -> bool:
    """Legacy rate comparison; _e5_conditions is the E5 condition (counts)."""
    if not isinstance(before, dict):
        return True
    return all(
        float(after.get(key, 0.0)) <= float(before.get(key, 0.0)) + 1e-9
        for key in held_out_ids
    )


def _paper_row_replay(
    bench: dict[str, Any],
    calibration: dict[str, Any],
    *,
    held_out_ids: Sequence[str],
) -> dict[str, Any]:
    name = str(bench.get("cell") or "")
    original = Path("output") / name
    released_pdf = Path(str(bench.get("pdf") or ""))
    record = _read_json(Path("work/prose-checks/bench") / name / "style_pass.json") or {}
    released_source = ""
    try:
        released_source = (
            Path("work/prose-checks/bench") / name / "paper.tex"
        ).read_text(encoding="utf-8")
    except OSError:
        pass
    after = _profile_pdf(released_pdf) if released_pdf.is_file() else None
    before_pdf = original / "paper.pdf"
    before_profile = _profile_pdf(before_pdf) if before_pdf.is_file() else None
    before_score = (
        prose_style.composite_style_score(before_profile, calibration)
        if before_profile is not None
        else None
    )
    row: dict[str, Any] = {
        "cell": name,
        "arm": "rev2" if name.startswith("p1e_rev2") else "rev0",
        "family": "replay-bench",
        "style_pass_ran": bool(record.get("ran")),
        "rolled_back": bool(record.get("rolled_back")),
        "accepted_rewrites": int(record.get("n_rewrites_accepted") or 0),
        "accepted_missing_from_release": _accepted_missing(record, released_source),
        "composite_before": (before_score or {}).get("composite"),
        "composite_before_measured_on": (
            "paper.pdf (the 1e release, before any style pass)"
        ),
        "composite_after_measured_on": "paper.pdf (replay compile of released paper.tex)",
        "targeted_repair": _targeted_summary(record),
    }
    if after is None:
        row["composite_after"] = "not measured: replay bench paper.pdf missing"
        row["strong_patterns_over_2x_p90"] = "not measured: replay bench paper.pdf missing"
        row["held_out_patterns_after_per_1000"] = "not measured: replay bench paper.pdf missing"
        row["detector_holds"] = False
        return row
    score = prose_style.composite_style_score(after, calibration)
    row["composite_after"] = score["composite"]
    row["composite_at_or_below_anchor_p90"] = score["at_or_below_anchors_p90"]
    row["strong_patterns_over_2x_p90"] = _strong_over(after, calibration)
    row["held_out_patterns_after_per_1000"] = _held_out(after, held_out_ids)
    row["held_out_patterns_after_counts"] = _held_out_counts(after, held_out_ids)
    row["after_words"] = after.get("n_words")
    row["held_out_patterns_before_per_1000"] = (
        _held_out(before_profile, held_out_ids)
        if before_profile is not None
        else "not measured: no before PDF"
    )
    if before_profile is not None:
        row["held_out_patterns_before_counts"] = _held_out_counts(
            before_profile, held_out_ids
        )
        row["before_words"] = before_profile.get("n_words")
    if before_profile is not None:
        conditions = _e5_conditions(
            before_profile, after, calibration=calibration, held_out_ids=held_out_ids
        )
        row["e5"] = conditions
        row["contrast_family"] = _contrast_family_row(
            before_profile, after, calibration
        )
        row["detector_holds"] = conditions["pass"]
    else:
        row["e5"] = {"pass": False, "error": "no before PDF"}
        row["detector_holds"] = False
    return row


def _substitutes_for_replay(calibration: dict[str, Any]) -> dict[str, int]:
    total = {"instead_of": 0, "as_opposed_to": 0, "rather_than": 0}
    for bench in _replay_cells():
        path = Path(str(bench.get("pdf") or ""))
        if not path.is_file():
            continue
        profile = _profile_pdf(path)
        extracted = prose_style.extract_pdf(str(path))
        counts = prose_style.substitute_counts(extracted["text"])
        total["instead_of"] += counts["instead_of"]
        total["as_opposed_to"] += counts["as_opposed_to"]
        total["rather_than"] += int(profile["patterns"]["t_rather_than"]["count"])
    return total


def _anchors_block(calibration: dict[str, Any]) -> dict[str, Any]:
    composite = calibration.get("composite") or {}
    patterns = calibration.get("patterns") or {}
    strong = {
        pattern_id: float((patterns.get(pattern_id) or {}).get("p90_per_1000") or 0.0)
        for pattern_id in prose_style.STRONG_PATTERN_IDS
    }
    held_out = {
        pattern_id: float((patterns.get(pattern_id) or {}).get("p90_per_1000") or 0.0)
        for pattern_id in _held_out_ids()
    }
    family = {
        "p90_per_1000": float(
            (patterns.get("t_contrast_family") or {}).get("p90_per_1000") or 0.0
        ),
        "auc_anchors_vs_machine": (
            (calibration.get("composite") or {})
            .get("per_pattern_auc", {})
            .get("t_contrast_family")
        ),
    }
    return {
        "p90_composite": composite.get("anchors_p90_composite"),
        "median_composite": composite.get("anchors_median_composite"),
        "strong_pattern_p90_per_1000": strong,
        "held_out_patterns_p90_per_1000": held_out,
        "contrast_family": family,
    }


def _detector_block(calibration: dict[str, Any]) -> dict[str, Any]:
    frozen = calibration.get("frozen") or {}
    composite = calibration.get("composite") or {}
    return {
        "calibration_path": "runs/phase1g_detector_calibration.json",
        "heldout_freeze_path": "runs/phase1g_heldout_patterns.json",
        "medium": "pdf",
        "detector_sha256": frozen.get("detector_code_sha256"),
        "thresholds_sha256": frozen.get("thresholds_sha256"),
        "anchor_manifest_sha256": frozen.get("anchor_manifest_sha256"),
        "validation_auc": composite.get("auc_anchors_vs_machine_corpus"),
        "validation_n_anchors": (calibration.get("corpus") or {}).get("n_anchors"),
        "validation_n_machine": (calibration.get("corpus") or {}).get(
            "n_machine_papers"
        ),
        "frozen_at": frozen.get("frozen_at"),
    }


def _replay_cells() -> list[dict[str, Any]]:
    profiles = _read_json(BENCH_RESULTS / "bench_pdf_profiles.json") or {}
    return list(profiles.get("cells") or [])


def _manifest_released(manifest_path: Path) -> list[dict[str, Any]]:
    manifest = _read_json(manifest_path) or {}
    released: list[dict[str, Any]] = []
    for cell in manifest.get("cells") or []:
        if not isinstance(cell, dict):
            continue
        outcome = cell.get("outcome") or {}
        value = outcome.get("released")
        if value is None:
            value = bool(cell.get("released"))
        if value:
            released.append(cell)
    return released


def _old_rows() -> dict[str, dict[str, Any]]:
    payload = _read_json(OLD_PROFILE) or {}
    return {
        str(row.get("cell")): row
        for row in payload.get("papers") or []
        if isinstance(row, dict)
    }


def _e5_summary(papers: Sequence[dict[str, Any]]) -> dict[str, Any]:
    conditions = {"composite": 0, "strong_patterns": 0, "held_out_patterns": 0}
    failures: list[dict[str, str]] = []
    for paper in papers:
        e5 = paper.get("e5") or {}
        if not e5:
            failures.append({"cell": str(paper.get("cell")), "reason": "E5 not measured"})
            continue
        if e5.get("error"):
            failures.append({"cell": str(paper.get("cell")), "reason": str(e5["error"])})
            continue
        for key in conditions:
            if not (e5.get(key) or {}).get("pass"):
                conditions[key] += 1
                failures.append({"cell": str(paper.get("cell")), "reason": key})
    n_pass = sum(1 for paper in papers if (paper.get("e5") or {}).get("pass"))
    return {
        "conditions": {
            "composite": "composite <= the anchors' P90 composite",
            "strong_patterns": (
                "no strong pattern (the contrast family included) above twice "
                "its anchor P90"
            ),
            "held_out_patterns": (
                "every held-out pattern's COUNT no higher after the pass than "
                "before, on one PDF medium (decision E: counts, not rates per "
                "1,000 words; the rates are reported beside the counts)"
            ),
        },
        "n_papers": len(papers),
        "n_pass": n_pass,
        "n_fail": len(papers) - n_pass,
        "failures_by_condition": conditions,
        "failures": failures,
        "pass": len(papers) > 0 and n_pass == len(papers),
    }


def build(
    phase: str,
    calibration: dict[str, Any],
    *,
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, Any]:
    held_out_ids = _held_out_ids()
    papers: list[dict[str, Any]] = []
    if phase == "batch":
        old_rows = _old_rows()
        for cell in _manifest_released(manifest_path):
            try:
                papers.append(
                    _paper_row_batch(
                        cell,
                        calibration,
                        held_out_ids=held_out_ids,
                        old_rows=old_rows,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - a missing before render is an unknown
                papers.append(
                    {
                        "cell": str(cell.get("name") or ""),
                        "arm": str(cell.get("arm") or ""),
                        "family": str(cell.get("family") or "dev"),
                        "e5": {
                            "pass": False,
                            "error": type(exc).__name__ + ": " + str(exc),
                        },
                        "detector_holds": False,
                    }
                )
    else:
        previous = _read_json(OUT_JSON) or {}
        previous_rows: list[dict[str, Any]] = []
        seen_cells: set[str] = set()
        for row in previous.get("papers") or []:
            if not isinstance(row, dict):
                continue
            cell = str(row.get("cell") or "")
            if cell in seen_cells:
                continue
            seen_cells.add(cell)
            previous_rows.append(row)
        stored_extended = False
        for bench in _replay_cells():
            if bench.get("error"):
                continue
            if not Path(str(bench.get("pdf") or "")).is_file():
                # The bench copies are reproducible intermediates and may have
                # been cleaned from the tree; keep the last measured rows
                # instead of replacing them with "not measured".
                if previous_rows and not stored_extended:
                    papers.extend(previous_rows)
                    stored_extended = True
                continue
            papers.append(
                _paper_row_replay(bench, calibration, held_out_ids=held_out_ids)
            )
    substitutes = _substitutes_for_replay(calibration) if phase != "batch" else {
        "instead_of": "per paper: contrast_family.before/after.member_counts",
        "as_opposed_to": "per paper: contrast_family.before/after.member_counts",
        "rather_than": "per paper: contrast_family.before/after.member_counts",
    }
    return {
        "schema": "phase1g-prose-profile",
        "phase": phase,
        "generated": _now(),
        "medium": {
            "before": "PDF text of the Writer-stage render (paper_diagnostic.pdf)",
            "after": "PDF text of the released paper.pdf",
            "note": (
                "Phase 1g section 6.2: one text medium for every measurement; "
                "headings scored from the PDF section structure; display floats "
                "(tables and figures) and the reference list excluded from the "
                "prose patterns."
            ),
        },
        "detector": _detector_block(calibration),
        "anchors": _anchors_block(calibration),
        "held_out": {
            "pattern_ids": held_out_ids,
            "freeze_file": str(HELDOUT_PATH),
            "frozen": _read_json(HELDOUT_PATH),
        },
        "papers": papers,
        "substitutes": substitutes,
        "e5": _e5_summary(papers),
        "n_papers": len(papers),
    }


def render_markdown(payload: dict[str, Any], calibration: dict[str, Any]) -> str:
    lines = ["# Phase 1g prose profile (sections 6.2-6.5)", ""]
    lines.append("Generated: " + payload["generated"] + " (phase: " + payload["phase"] + ")")
    detector = payload["detector"]
    lines.append("")
    lines.append("Detector: src/prose_style.py sha256 " + str(detector.get("detector_sha256")))
    lines.append("")
    lines.append(
        "Validation: AUC "
        + str(detector.get("validation_auc"))
        + " on "
        + str(detector.get("validation_n_anchors"))
        + " pre-2022 anchors vs "
        + str(detector.get("validation_n_machine"))
        + " 1e recorded-released papers; anchor P90 composite "
        + str(payload["anchors"].get("p90_composite"))
        + "; thresholds sha256 "
        + str(detector.get("thresholds_sha256"))
        + "."
    )
    lines.append("")
    medium = payload.get("medium") or {}
    lines.append("## Medium (section 6.2)")
    lines.append("")
    lines.append("- before: " + str(medium.get("before")))
    lines.append("- after: " + str(medium.get("after")))
    lines.append("- " + str(medium.get("note")))
    lines.append("")
    e5 = payload.get("e5") or {}
    lines.append("## E5 (section 6.5): three conditions per paper")
    lines.append("")
    lines.append(
        "- pass " + str(e5.get("n_pass")) + " / " + str(e5.get("n_papers"))
        + "; failures by condition: " + json.dumps(e5.get("failures_by_condition"))
    )
    for label, text in (e5.get("conditions") or {}).items():
        lines.append("- " + label + ": " + str(text))
    lines.append("")
    lines.append("| paper | family | style pass | rolled back | accepted | missing from release | composite before | composite after | comp. pass | strong pass | held-out pass | E5 pass |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for paper in payload["papers"]:
        lines.append(
            "| "
            + str(paper["cell"])
            + " | "
            + str(paper["family"])
            + " | "
            + ("yes" if paper["style_pass_ran"] else "no")
            + " | "
            + ("yes" if paper["rolled_back"] else "no")
            + " | "
            + str(paper["accepted_rewrites"])
            + " | "
            + str(paper["accepted_missing_from_release"])
            + " | "
            + str(paper["composite_before"])
            + " | "
            + str(paper["composite_after"])
            + " | "
            + str((paper.get("e5") or {}).get("composite", {}).get("pass"))
            + " | "
            + str((paper.get("e5") or {}).get("strong_patterns", {}).get("pass"))
            + " | "
            + str((paper.get("e5") or {}).get("held_out_patterns", {}).get("pass"))
            + " | "
            + str(paper["detector_holds"])
            + " |"
        )
    lines.append("")
    lines.append("## Strong patterns after the pass (over twice P90)")
    lines.append("")
    for paper in payload["papers"]:
        over = paper["strong_patterns_over_2x_p90"]
        if isinstance(over, list):
            rendered = ", ".join(
                str(entry["pattern"]) + " " + str(entry["rate_per_1000"]) + "/1k (P90 " + str(entry["p90_per_1000"]) + ")"
                for entry in over
            ) or "none"
        else:
            rendered = str(over)
        lines.append("- " + str(paper["cell"]) + ": " + rendered)
    lines.append("")
    lines.append("## Held-out patterns, before -> after (count; per 1,000 words beside it)")
    lines.append("")
    lines.append(
        "Phase 1j decision E (plan section 8.4): the E5 condition compares COUNTS, "
        "so a step that shortens the paper cannot mark an untouched pattern as "
        "risen. Each cell is count -> count (per-1,000 -> per-1,000)."
    )
    lines.append("")
    held_out_ids = (
        (payload.get("held_out") or {}).get("pattern_ids")
        or _held_out_ids()
    )
    lines.append("| paper | " + " | ".join(held_out_ids) + " |")
    lines.append("|---|" + "---|" * len(held_out_ids))
    for paper in payload["papers"]:
        after = paper.get("held_out_patterns_after_per_1000")
        before = paper.get("held_out_patterns_before_per_1000")
        after_counts = paper.get("held_out_patterns_after_counts")
        before_counts = paper.get("held_out_patterns_before_counts")
        cells = []
        for key in held_out_ids:
            if isinstance(after, dict):
                before_rate = before.get(key) if isinstance(before, dict) else "?"
                if isinstance(after_counts, dict):
                    before_count = before_counts.get(key) if isinstance(before_counts, dict) else "?"
                    cells.append(
                        str(before_count) + " -> " + str(after_counts.get(key))
                        + " (" + str(before_rate) + " -> " + str(after.get(key)) + "/1k)"
                    )
                else:
                    cells.append(
                        str(before_rate) + " -> " + str(after.get(key))
                        + "/1k (counts not recorded)"
                    )
            else:
                cells.append(str(after))
        lines.append("| " + str(paper["cell"]) + " | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Targeted repair (section 5.4)")
    lines.append("")
    for paper in payload["papers"]:
        targeted = paper["targeted_repair"]
        lines.append(
            "- "
            + str(paper["cell"])
            + ": attempts "
            + str(targeted["attempts"])
            + ", accepts "
            + str(targeted["accepts"])
            + ", removal rate "
            + str(targeted["removal_rate"])
        )
        for pattern_id, entry in (targeted.get("per_pattern") or {}).items():
            lines.append(
                "  - "
                + pattern_id
                + ": attempts "
                + str(entry["attempts"])
                + ", accepts "
                + str(entry["accepts"])
                + ", before "
                + str(entry["rate_before_per_1000"])
                + " -> after "
                + str(entry["rate_after_per_1000"])
                + ", removal "
                + str(entry["removal_rate"])
            )
            for reason in entry.get("rejections") or []:
                lines.append("    - rejected: " + str(reason))
    lines.append("")
    lines.append("## Contrast family (section 6.3)")
    lines.append("")
    for paper in payload["papers"]:
        family = paper.get("contrast_family")
        if not isinstance(family, dict):
            continue
        before = family.get("before") or {}
        after = family.get("after") or {}
        lines.append(
            "- " + str(paper["cell"]) + ": "
            + str(before.get("rate_per_1000")) + " -> " + str(after.get("rate_per_1000"))
            + " per 1,000 words (anchors P90 " + str(family.get("p90_per_1000"))
            + "; within P90 = " + str(family.get("within_anchors_p90")) + ")"
        )
    lines.append("")
    lines.append("## E5 failures (section 6.5)")
    lines.append("")
    failures = e5.get("failures") or [] if isinstance(e5, dict) else []
    if failures:
        for item in failures:
            lines.append("- " + str(item.get("cell")) + ": " + str(item.get("reason")))
    else:
        lines.append("- none")
    lines.append("")
    lines.append("## Substitutes (section 5.5)")
    lines.append("")
    substitutes = payload.get("substitutes") or {}
    lines.append(
        "- instead of: " + str(substitutes.get("instead_of")) + "; as opposed to: "
        + str(substitutes.get("as_opposed_to")) + "; rather than: "
        + str(substitutes.get("rather_than"))
    )
    lines.append("")
    return "\n".join(lines)


def _composite_of(profile: dict[str, Any], calibration: dict[str, Any]) -> float:
    return float(prose_style.composite_style_score(profile, calibration)["composite"])


def _pattern_count(profile: dict[str, Any], pattern_id: str) -> int:
    return int(((profile.get("patterns") or {}).get(pattern_id) or {}).get("count") or 0)


def _pattern_rate(profile: dict[str, Any], pattern_id: str) -> float:
    return round(
        float(
            ((profile.get("patterns") or {}).get(pattern_id) or {}).get(
                "rate_per_1000", 0.0
            )
        ),
        4,
    )


def build_before_after_1f(
    calibration: dict[str, Any],
    *,
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, Any]:
    """Section 6.2: recompute the 1f before/after table on ONE PDF medium.

    Before = PDF text of the Writer-stage render (paper_diagnostic.pdf; rebuilt
    from paper_writer_stage.tex where the compile-repair rollback overwrote it).
    After = the released paper.pdf.  The old numbers are carried next to the new
    ones: before on the LaTeX source (style_pass.json), after on the released
    PDF (runs/phase1f_prose_profile.json).  This is the I8/I15 correction.
    """
    held_out_ids = _held_out_ids()
    old_rows = _old_rows()
    cells: list[dict[str, Any]] = []
    for cell in _manifest_released(manifest_path):
        run_dir = Path(str(cell.get("run_dir") or ""))
        name = str(cell.get("name") or run_dir.name)
        released_pdf = run_dir / "paper.pdf"
        if not released_pdf.is_file():
            continue
        record = _read_json(run_dir / "style_pass.json") or {}
        before_pdf, before_medium = _writer_stage_pdf(run_dir)
        writer_source = run_dir / "paper_writer_stage.tex"
        source_profile = (
            prose_style.profile_tex_file(str(writer_source))
            if writer_source.is_file()
            else None
        )
        before = _profile_pdf(before_pdf)
        after = _profile_pdf(released_pdf)
        old = old_rows.get(name) or {}
        old_before = record.get("composite_before")
        if isinstance(old_before, dict):
            old_before = old_before.get("composite")
        old_after_tex = record.get("composite_after")
        if isinstance(old_after_tex, dict):
            old_after_tex = old_after_tex.get("composite")
        conditions = _e5_conditions(
            before, after, calibration=calibration, held_out_ids=held_out_ids
        )
        cells.append(
            {
                "cell": name,
                "arm": str(cell.get("arm") or ""),
                "family": str(cell.get("family") or "dev"),
                "medium_before": before_medium,
                "medium_after": "paper.pdf (released PDF text)",
                "old": {
                    "composite_before_tex": old_before,
                    "composite_after_tex": old_after_tex,
                    "composite_after_pdf": old.get("composite_after"),
                    "h24_heading_repeat_before_tex": (
                        _pattern_count(source_profile, "h24_heading_repeat")
                        if source_profile is not None
                        else None
                    ),
                    "h08_dash_connectors_before_tex": (
                        _pattern_count(source_profile, "h08_dash_connectors")
                        if source_profile is not None
                        else None
                    ),
                },
                "new": {
                    "composite_before_pdf": _composite_of(before, calibration),
                    "composite_after_pdf": _composite_of(after, calibration),
                    "h24_heading_repeat_before": _pattern_count(
                        before, "h24_heading_repeat"
                    ),
                    "h24_heading_repeat_after": _pattern_count(
                        after, "h24_heading_repeat"
                    ),
                    "h08_dash_connectors_before": _pattern_count(
                        before, "h08_dash_connectors"
                    ),
                    "h08_dash_connectors_after": _pattern_count(
                        after, "h08_dash_connectors"
                    ),
                    "h08_dash_connectors_before_per_1000": _pattern_rate(
                        before, "h08_dash_connectors"
                    ),
                    "h08_dash_connectors_after_per_1000": _pattern_rate(
                        after, "h08_dash_connectors"
                    ),
                    "contrast_family_before_per_1000": _pattern_rate(
                        before, "t_contrast_family"
                    ),
                    "contrast_family_after_per_1000": _pattern_rate(
                        after, "t_contrast_family"
                    ),
                    "words_before": before.get("n_words"),
                    "words_after": after.get("n_words"),
                },
                "e5": conditions,
            }
        )
    old_before_values = [
        float(row["old"]["composite_before_tex"])
        for row in cells
        if isinstance(row["old"].get("composite_before_tex"), (int, float))
    ]
    new_before_values = [
        float(row["new"]["composite_before_pdf"]) for row in cells
    ]
    old_after_values = [
        float(row["old"]["composite_after_pdf"])
        for row in cells
        if isinstance(row["old"].get("composite_after_pdf"), (int, float))
    ]
    new_after_values = [float(row["new"]["composite_after_pdf"]) for row in cells]
    h24_tex = [
        float(row["old"]["h24_heading_repeat_before_tex"])
        for row in cells
        if isinstance(row["old"].get("h24_heading_repeat_before_tex"), (int, float))
    ]
    h24_pdf = [float(row["new"]["h24_heading_repeat_before"]) for row in cells]
    h08_tex = [
        float(row["old"]["h08_dash_connectors_before_tex"])
        for row in cells
        if isinstance(row["old"].get("h08_dash_connectors_before_tex"), (int, float))
    ]
    h08_pdf = [float(row["new"]["h08_dash_connectors_before"]) for row in cells]
    old_h08_after = []
    for row in cells:
        old_row = old_rows.get(str(row.get("cell"))) or {}
        held = old_row.get("held_out_patterns_after_per_1000")
        if isinstance(held, dict) and isinstance(
            held.get("h08_dash_connectors"), (int, float)
        ):
            old_h08_after.append(float(held["h08_dash_connectors"]))
    new_h08_after = [
        float(row["new"]["h08_dash_connectors_after_per_1000"]) for row in cells
    ]

    def mean(values: Sequence[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    return {
        "schema": "phase1g-style-before-after-1f",
        "generated": _now(),
        "phase": "1f",
        "correction": "I8/I15: both sides on the same PDF medium",
        "medium": {
            "before": (
                "PDF text of the Writer-stage render (paper_diagnostic.pdf; "
                "rebuilt from paper_writer_stage.tex where the 1f compile-repair "
                "rollback overwrote the diagnostic)"
            ),
            "after": "PDF text of the released paper.pdf",
            "note": (
                "Display floats (tables and figures) and the reference list are "
                "excluded from the prose patterns; headings are scored from the "
                "PDF section structure."
            ),
        },
        "calibration": {
            "path": "runs/phase1g_detector_calibration.json",
            "detector_sha256": (calibration.get("frozen") or {}).get(
                "detector_code_sha256"
            ),
            "thresholds_sha256": (calibration.get("frozen") or {}).get(
                "thresholds_sha256"
            ),
            "anchors_p90_composite": (calibration.get("composite") or {}).get(
                "anchors_p90_composite"
            ),
            "contrast_family_p90_per_1000": (
                (calibration.get("patterns") or {}).get("t_contrast_family") or {}
            ).get("p90_per_1000"),
        },
        "cells": cells,
        "summary": {
            "n_papers": len(cells),
            "old_composite_before_tex_mean": mean(old_before_values),
            "new_composite_before_pdf_mean": mean(new_before_values),
            "old_composite_after_pdf_mean": mean(old_after_values),
            "new_composite_after_pdf_mean": mean(new_after_values),
            "h24_count_before_tex_mean": mean(h24_tex),
            "h24_count_before_pdf_mean": mean(h24_pdf),
            "h08_count_before_tex_mean": mean(h08_tex),
            "h08_count_before_pdf_mean": mean(h08_pdf),
            "old_h08_after_pdf_mean_per_1000": mean(old_h08_after),
            "new_h08_after_pdf_mean_per_1000": mean(new_h08_after),
            "e5": _e5_summary(cells),
        },
    }


def render_before_after_md(payload: dict[str, Any]) -> str:
    lines = [
        "# Phase 1f before/after style table, one PDF medium (Phase 1g section 6.2)",
        "",
        "Generated: " + str(payload.get("generated")),
        "",
        "- before: " + str((payload.get("medium") or {}).get("before")),
        "- after: " + str((payload.get("medium") or {}).get("after")),
        "- " + str((payload.get("medium") or {}).get("note")),
        "- correction: " + str(payload.get("correction")),
        "",
        "| paper | old before (TeX) | old after (PDF) | new before (PDF writer) | new after (PDF released) | before delta | after delta | h24 TeX -> writer | h24 writer -> released | family before -> after /1k |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in payload.get("cells") or []:
        old = row.get("old") or {}
        new = row.get("new") or {}
        old_before = old.get("composite_before_tex")
        new_before = new.get("composite_before_pdf")
        old_after = old.get("composite_after_pdf")
        new_after = new.get("composite_after_pdf")
        before_delta = (
            round(float(new_before) - float(old_before), 4)
            if isinstance(old_before, (int, float))
            else "n/a"
        )
        after_delta = (
            round(float(new_after) - float(old_after), 4)
            if isinstance(old_after, (int, float))
            else "n/a"
        )
        lines.append(
            "| " + str(row.get("cell"))
            + " | " + str(old_before)
            + " | " + str(old_after)
            + " | " + str(new_before)
            + " | " + str(new_after)
            + " | " + str(before_delta)
            + " | " + str(after_delta)
            + " | " + str(old.get("h24_heading_repeat_before_tex"))
            + " -> " + str(new.get("h24_heading_repeat_before"))
            + " | " + str(new.get("h24_heading_repeat_before"))
            + " -> " + str(new.get("h24_heading_repeat_after"))
            + " | " + str(new.get("contrast_family_before_per_1000"))
            + " -> " + str(new.get("contrast_family_after_per_1000"))
            + " |"
        )
    summary = payload.get("summary") or {}
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "- old before mean (TeX source): " + str(summary.get("old_composite_before_tex_mean")),
            "- new before mean (Writer-stage PDF): " + str(summary.get("new_composite_before_pdf_mean")),
            "- old after mean (released PDF): " + str(summary.get("old_composite_after_pdf_mean")),
            "- new after mean (released PDF): " + str(summary.get("new_composite_after_pdf_mean")),
            "- h24 heading-repeat count before: TeX " + str(summary.get("h24_count_before_tex_mean"))
            + " vs PDF " + str(summary.get("h24_count_before_pdf_mean")),
            "- h08 dash-connector count before: TeX " + str(summary.get("h08_count_before_tex_mean"))
            + " vs PDF " + str(summary.get("h08_count_before_pdf_mean")),
            "- h08 released-side rate (per 1,000 words): old PDF measurement "
            + str(summary.get("old_h08_after_pdf_mean_per_1000"))
            + " vs table/ref-excluded PDF " + str(summary.get("new_h08_after_pdf_mean_per_1000")),
            "- E5 on 1f released papers: " + json.dumps((summary.get("e5") or {}).get("failures_by_condition")),
            "",
            "The old columns are the 1f report's numbers (style_pass.json composite_before on the "
            "LaTeX source; runs/phase1f_prose_profile.json composite_after on the released PDF). "
            "The new columns are both measured on PDF text: the Writer-stage render before, the "
            "released PDF after. The old table is kept so the medium effect is visible.",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("auto", "batch", "replay", "before-after-1f"),
        default="auto",
    )
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--calibration", default=str(CALIBRATION_PATH))
    parser.add_argument("--out", default=str(OUT_JSON))
    parser.add_argument("--out-md", default=str(OUT_MD))
    parser.add_argument("--before-after-json", default=str(BEFORE_AFTER_JSON))
    parser.add_argument("--before-after-md", default=str(BEFORE_AFTER_MD))
    args = parser.parse_args(list(argv) if argv is not None else None)
    calibration = _read_json(Path(args.calibration))
    if not isinstance(calibration, dict):
        raise SystemExit("calibration not found: " + str(args.calibration))
    manifest_path = Path(args.manifest)
    if args.phase == "before-after-1f":
        payload = build_before_after_1f(calibration, manifest_path=manifest_path)
        out = Path(args.before_after_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        out_md = Path(args.before_after_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_before_after_md(payload) + "\n", encoding="utf-8")
        print(
            "wrote " + str(out) + " and " + str(out_md)
            + " (n_papers " + str(len(payload.get("cells") or [])) + ")",
            file=sys.stderr,
        )
        return 0
    phase = args.phase
    if phase == "auto":
        phase = "batch" if manifest_path.is_file() else "replay"
    payload = build(phase, calibration, manifest_path=manifest_path)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(payload, calibration) + "\n", encoding="utf-8")
    print(
        "wrote " + str(out) + " and " + str(out_md) + " (phase " + phase
        + ", n_papers " + str(payload["n_papers"])
        + ", E5 pass " + str((payload.get("e5") or {}).get("n_pass")) + "/"
        + str((payload.get("e5") or {}).get("n_papers")) + ")",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
