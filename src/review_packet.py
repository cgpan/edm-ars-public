"""The paperwork beside a paper: review packet, unresolved issues.

Until 2026-11-01 a manuscript carried its own review metadata: a WARNING
banner in a quote at the top and the Critic's report as verbatim JSON in an
appendix. A reader met the pipeline's internal verdict before the research
question, and a reviewer read "unresolved methodological issues" before the
first sentence.

The owner's decision (Phase 1b §1) moves all of it beside the paper:

  * review_packet.md     - for a released paper: the Critic's report, the
                          invariant findings, the run status and the
                          deterministic checks. This is what a human reads
                          before deciding whether to trust the paper.
  * unresolved_issues.md - for a run that ends INCOMPLETE because a critical
                          issue survived the revision budget: what is wrong,
                          why it is not fixed, and what would fix it.
  * paper_draft_unresolved.pdf - that run's PDF, renamed so nobody mistakes
                          it for a finished paper.

Nothing here decides anything. The release decision has already been made by
the time these are written; this module only makes it legible.
"""
from __future__ import annotations

import os
import shutil
from datetime import datetime, timezone
from typing import Any, Optional

#: The blocks of a Critic report that can carry issues.
_DIMENSION_SUFFIX = "_review"


def collect_issues(review_report: Optional[dict]) -> list[dict[str, Any]]:
    """Every issue the Critic raised, tagged with the dimension it came from."""
    issues: list[dict[str, Any]] = []
    if not isinstance(review_report, dict):
        return issues
    for key, block in review_report.items():
        if not key.endswith(_DIMENSION_SUFFIX) or not isinstance(block, dict):
            continue
        for issue in block.get("issues") or []:
            if isinstance(issue, dict):
                issues.append(dict(issue, dimension=key[: -len(_DIMENSION_SUFFIX)]))
    return issues


def unresolved_criticals(review_report: Optional[dict]) -> list[dict[str, Any]]:
    """Critical issues still open when the revision budget ran out.

    The Critic's own verdict evaluation counts them (n_critical); this returns
    the text, so unresolved_issues.md can say what they are rather than how
    many.
    """
    return [
        issue
        for issue in collect_issues(review_report)
        if str(issue.get("severity", "")).lower() == "critical"
    ]


def _bullets(issues: list[dict[str, Any]]) -> str:
    if not issues:
        return "_none_\n"
    lines = []
    for issue in issues:
        severity = issue.get("severity", "?")
        dimension = issue.get("dimension", "?")
        description = str(issue.get("description", "")).strip()
        recommendation = str(issue.get("recommendation", "")).strip()
        lines.append(f"- **[{severity}] {dimension}** - {description}")
        if recommendation:
            lines.append(f"  - fix: {recommendation}")
    return "\n".join(lines) + "\n"


def write_unresolved_issues(
    output_dir: str,
    *,
    review_report: Optional[dict],
    status: dict[str, Any],
    run_dir: Optional[str] = None,
) -> str:
    """unresolved_issues.md: what survived the revision budget, in prose."""
    issues = unresolved_criticals(review_report)
    path = os.path.join(output_dir, "unresolved_issues.md")
    released = status.get("released")
    has_draft_pdf = os.path.isfile(
        os.path.join(output_dir, "paper_draft_unresolved.pdf")
    )
    draft_lines = (
        [
            "This run's manuscript is **not** a finished paper. The issues below",
            "survived every revision cycle the budget allowed, so the PDF beside",
            "this file is a draft (paper_draft_unresolved.pdf), not a paper.",
        ]
        if has_draft_pdf
        else [
            "This run's manuscript is **not** a finished paper. The issues below",
            "survived every revision cycle the budget allowed, and no draft PDF",
            "was produced for this run.",
        ]
    )
    lines = [
        "# Unresolved issues",
        "",
        f"Written {datetime.now(timezone.utc).isoformat(timespec='seconds')}.",
        f"Run: {run_dir or output_dir}",
        f"Released: **{released}** - {status.get('reason', '')}",
        "",
        *draft_lines,
        "",
        "## Critical issues",
        "",
        _bullets(issues),
        "",
        "## What the release decision saw",
        "",
        "| signal | value |",
        "|---|---|",
    ]
    for signal in (status.get("release") or {}).get("signals") or []:
        lines.append(
            f"| {signal.get('code')} | {str(signal.get('text'))[:160]} |"
        )
    lines.append("")
    if not issues:
        lines.append(
            "No critical issue was left open by the Critic. The run was "
            "blocked by a deterministic signal listed above instead.\n"
        )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def save_unresolved_pdf(output_dir: str) -> Optional[str]:
    """Copy paper.pdf next to the paper as paper_draft_unresolved.pdf."""
    source = os.path.join(output_dir, "paper.pdf")
    if not os.path.exists(source):
        return None
    target = os.path.join(output_dir, "paper_draft_unresolved.pdf")
    shutil.copyfile(source, target)
    return target


def write_review_disclosure(
    output_dir: str,
    *,
    review_report: Optional[dict],
) -> str:
    """Write the Critic-status portion of the packet BEFORE the checks run.

    Phase 1d §3: INV_UNVERIFIED_BLOCK_MISSING asks whether a non-PASS run
    discloses that fact in the packet beside its paper. The packet used to be
    written at the END of VERIFYING, after the invariant battery, so the
    check could never see it and every unverified run carried a false
    critical finding (Phase 1c report item 5). The disclosure now exists
    before the battery reads it. The full packet overwrites this file later;
    the check is not weakened: it still requires this fact, and it still
    fires when neither file exists.
    """
    path = os.path.join(output_dir, "review_packet.md")
    review = review_report or {}
    verdict = review.get("effective_verdict") or review.get("overall_verdict")
    lines = [
        "# Review packet",
        "",
        f"Disclosure written {datetime.now(timezone.utc).isoformat(timespec='seconds')},",
        "before the deterministic checks ran. The full packet is written",
        "after the release decision and overwrites this file.",
        "",
        "## Critic",
        "",
        f"- verdict: **{verdict}**",
        f"- effective verdict: {review.get('effective_verdict')}",
        f"- unverified: {review.get('unverified')}",
        "",
        "The deterministic findings and the release decision belong below;",
        "until they run, this file records only the Critic verdict.",
        "",
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path

def write_review_packet(
    output_dir: str,
    *,
    status: dict[str, Any],
    findings: list[Any],
    review_report: Optional[dict],
    journal_format: Optional[dict] = None,
    latex_repair: Optional[dict] = None,
    reference_report: Optional[dict] = None,
    deleted_sentences: Optional[list] = None,
    unknown_primary_claims: Optional[list] = None,
    software_versions: Optional[dict] = None,
    methods_quality: Optional[list] = None,
    finalize: Optional[dict] = None,
    truncation: Optional[dict] = None,
) -> str:
    """review_packet.md: everything a human needs before trusting the paper."""
    path = os.path.join(output_dir, "review_packet.md")
    review = review_report or {}
    lines = [
        "# Review packet",
        "",
        f"Written {datetime.now(timezone.utc).isoformat(timespec='seconds')}.",
        "",
        "The paper is the manuscript. This file is everything the pipeline",
        "knows about it, kept beside the paper rather than inside it.",
        "",
        "## Release decision",
        "",
        f"- released: **{status.get('released')}**",
        f"- reason: {status.get('reason', '')}",
        f"- blocking mode: {status.get('blocking_mode')}",
        "",
        "| signal | blocking | detail |",
        "|---|---|---|",
    ]
    for signal in (status.get("release") or {}).get("signals") or []:
        lines.append(
            f"| {signal.get('code')} | {signal.get('blocking')} | "
            f"{str(signal.get('text'))[:200]} |"
        )
    if not ((status.get("release") or {}).get("signals")):
        lines.append("| _none_ | | |")

    lines += [
        "",
        "## Critic",
        "",
        f"- verdict: **{review.get('overall_verdict')}** "
        f"(effective: {review.get('effective_verdict')})",
        f"- quality score: {review.get('overall_quality_score')}",
        f"- unverified: {review.get('unverified')}",
        "",
        "### Issues",
        "",
        _bullets(collect_issues(review)),
    ]

    rendered = review.get("revision_instructions") or {}
    if not isinstance(rendered, dict):
        # Phase 1i P0: an older recorded review report can hold the flattened
        # string this injection used to write. Print it as one block instead
        # of calling .values() on a str (which crashed the whole packet).
        legacy = str(rendered).strip()
        lines += ["", "### Instructions the agents were given", ""]
        lines.append("- recorded instructions (unstructured): " + legacy[:2000])
        rendered = {}
    if any(rendered.values()):
        lines += ["", "### Instructions the agents were given", ""]
        for agent, text in rendered.items():
            if text:
                lines.append(f"- **{agent}**: {str(text)[:400]}")

    lines += ["", "## Deterministic checks", ""]
    if journal_format:
        lines.append(
            f"- journal format: **{journal_format.get('passed')}** "
            f"({len(journal_format.get('error_codes') or [])} error(s), "
            f"{len(journal_format.get('warning_codes') or [])} warning(s))"
        )
        for code in journal_format.get("error_codes") or []:
            lines.append(f"  - {code}")
    if latex_repair:
        lines.append(
            f"- LaTeX: {latex_repair.get('errors_after')} error(s) after "
            f"repair ({latex_repair.get('errors_before')} before, "
            f"{latex_repair.get('escapes')} character(s) escaped, "
            f"{latex_repair.get('rounds')} repair round(s))"
        )
    if reference_report:
        detail = (
            f"- references: {reference_report.get('verified', 0)} verified, "
            f"{reference_report.get('not_found', 0)} not found"
        )
        if reference_report.get("unresolved") is not None:
            detail += f", {reference_report.get('unresolved')} unresolved"
        share = reference_report.get("verified_share")
        if isinstance(share, (int, float)):
            detail += f" ({share:.0%} verified)"
        lines.append(detail)
    pdf = (latex_repair or {}).get("pdf_integrity") or {}
    if pdf:
        lines.append(
            f"- PDF text: raw keys **{pdf.get('raw_key_occurrences', 0)}**, "
            f"'??' **{pdf.get('placeholder_refs', 0)}**, "
            f"undefined refs **{len(pdf.get('undefined_references') or [])}**, "
            f"undefined cites **{len(pdf.get('undefined_citations') or [])}**"
        )
        if pdf.get("raw_keys"):
            lines.append(
                "  - raw keys: " + ", ".join(pdf["raw_keys"][:10])
            )
    lines.append(
        f"- unknown-key rewrites accepted: "
        f"{(latex_repair or {}).get('model_repair_rejected', 0)} model "
        "LaTeX repair(s) rejected"
    )

    if finalize:
        lines += ["", "## In-pipeline finalize (§3)", ""]
        ran = "**ran**" if finalize.get("ran") else "**did not run**"
        why = finalize.get("why") or finalize.get("error") or ""
        lines.append(f"- finalize: {ran}" + (f" - {why}" if why else ""))
        numbers = finalize.get("numbers") or {}
        if numbers:
            lines.append(
                f"- numbers.tex: {numbers.get('n_entries', 0)} key(s) "
                "regenerated from results.json/data_report.json"
            )
        tables = finalize.get("tables") or {}
        if tables:
            names = ", ".join(tables.get("names") or []) or "none"
            lines.append(f"- tables: {tables.get('n', 0)} regenerated ({names})")
        refs = finalize.get("references") or {}
        if refs.get("ran"):
            lines.append(
                f"- reference verification: {refs.get('verified', 0)} verified, "
                f"{refs.get('not_found', 0)} not found, "
                f"{refs.get('unresolved', 0)} unresolved"
            )
            rewrites = finalize.get("sentence_rewrites") or {}
            if rewrites:
                lines.append(
                    f"- sentences rewritten: {rewrites.get('rewritten', 0)}, "
                    f"deleted: {rewrites.get('deleted', 0)}"
                )
        elif refs:
            lines.append(
                f"- reference verification did NOT run: {refs.get('error') or refs.get('why')}"
            )
        compiled = finalize.get("compile") or {}
        if compiled:
            detail = (
                f"- released render: {compiled.get('pages', 0)} page(s), "
                f"{compiled.get('errors_after', 0)} LaTeX error(s) after "
                f"repair ({compiled.get('errors_before', 0)} before)"
            )
            if compiled.get("diagnostic_pdf"):
                detail += (
                    "; a differing pre-finalize render was saved as "
                    "paper_diagnostic.pdf (diagnostic only, never released)"
                )
            lines.append(detail)
        checks = finalize.get("checks") or {}
        if checks:
            lines.append(
                f"- deterministic checks: {checks.get('n_findings', 0)} "
                "finding(s) recorded in finalize.json"
            )
        calibration = (finalize.get("checks") or {}).get("calibration") or {}
        if calibration:
            lines += [
                "",
                "### Deterministic-check calibration (fixture recall, section 2.1)",
                "",
            ]
            available = calibration.get("available")
            lines.append(
                "- calibrated checks: "
                + str(calibration.get("n_calibrated") or 0)
                + " of "
                + str(calibration.get("n_checks") or 0)
                + ("" if available else " (calibration record NOT AVAILABLE)")
            )
            for name in calibration.get("uncalibrated_checks") or []:
                lines.append(
                    f"  - **UNVALIDATED**: {name} - recall not measured on the fixture"
                )
            by_code = calibration.get("by_code") or {}
            if by_code:
                lines += [
                    "",
                    "| observed check code | calibrated | recall | findings |",
                    "|---|---|---|---|",
                ]
                for code in sorted(by_code):
                    entry = by_code[code] or {}
                    recall = entry.get("recall")
                    if entry.get("calibrated") is True:
                        label = (
                            "yes (recall "
                            + f"{recall:.2f}"
                            + ")"
                            if isinstance(recall, (int, float))
                            else "yes"
                        )
                    else:
                        label = "**UNVALIDATED**"
                    recall_text = (
                        f"{recall:.2f}"
                        if isinstance(recall, (int, float))
                        else "-"
                    )
                    lines.append(
                        f"| {code} | {label} | {recall_text} | "
                        f"{entry.get('n_findings', 0)} |"
                    )
            false_positives = calibration.get("clean_copy_false_positives") or {}
            if false_positives:
                lines.append(
                    "- clean-copy false positives per check module: "
                    + ", ".join(
                        f"{key}={value}"
                        for key, value in sorted(false_positives.items())
                    )
                )
        consistency = finalize.get("consistency_review") or {}
        if consistency:
            lines += [
                "",
                "### Runtime consistency review (section 2.6)",
                "",
            ]
            if not consistency.get("ran"):
                detail = consistency.get("why") or consistency.get("error") or "not run"
                lines.append("- ran: **no** - " + str(detail)[:240])
            else:
                lines.append(
                    "- ran: **yes** (model "
                    + str(consistency.get("model") or "unknown")
                    + ", max_tokens "
                    + str(consistency.get("max_tokens") or "?")
                    + "); truncated: "
                    + str(consistency.get("truncated"))
                )
                lines.append(
                    "- findings: "
                    + str(consistency.get("n_findings", 0))
                    + " ("
                    + str(consistency.get("n_fixed", 0))
                    + " fixed by targeted rewrite, "
                    + str(consistency.get("n_logged", 0))
                    + " logged)"
                )
                if consistency.get("error"):
                    lines.append(
                        "  - review note: " + str(consistency["error"])[:240]
                    )
                consistency_findings = consistency.get("findings") or []
                if consistency_findings:
                    lines += [
                        "",
                        "| severity | code | span A | span B | status |",
                        "|---|---|---|---|---|",
                    ]
                    for finding in consistency_findings:
                        if not isinstance(finding, dict):
                            continue
                        quotes = (
                            "| "
                            + str(finding.get("severity", "?"))
                            + " | "
                            + str(finding.get("code", "?"))
                            + " | "
                            + str(finding.get("span_a", ""))[:160].replace("|", "\\|")
                            + " | "
                            + str(finding.get("span_b", ""))[:160].replace("|", "\\|")
                            + " | "
                            + str(finding.get("status", "?"))
                            + (
                                " ("
                                + str(finding.get("reason", ""))[:120].replace("|", "\\|")
                                + ")"
                                if finding.get("reason")
                                else ""
                            )
                            + " |"
                        )
                        lines.append(quotes)
            if consistency.get("figure_caption_mismatch"):
                lines.append(
                    "  - **fail-closed**: the review found a figure/caption "
                    "mismatch; it joins the deterministic figure-contract fact"
                )

    if truncation:
        n_records = truncation.get("n_records", 0)
        if n_records:
            lines += ["", "## Truncated responses (Phase 1d §1)", ""]
            lines.append(
                f"- {n_records} recorded; {truncation.get('n_used', 0)} used "
                "(release evidence); "
                f"{truncation.get('n_replaced', 0)} replaced by a successful "
                "retry (logged, not blocking)"
            )
            for record in (truncation.get("used") or [])[:10]:
                lines.append(
                    f"  - USED: {record.get('agent')} {record.get('model')} "
                    f"stopped at {record.get('max_tokens')} tokens "
                    f"({record.get('chars')} chars)"
                )

    if deleted_sentences:
        lines += [
            "",
            "## Sentences deleted by the unknown-key rule (§1)",
            "",
            "Each sentence below kept a key that does not exist after two "
            "targeted rewrites. The sentence and the claim it carried were "
            "removed; the run did not replace the number.",
            "",
            "| section | key | sentence |",
            "|---|---|---|",
        ]
        for item in deleted_sentences:
            sentence = str(item.get("sentence", "")).replace("|", "\\|")[:300]
            lines.append(
                f"| {item.get('section', '?')} | {item.get('key', '?')} | "
                f"{sentence} |"
            )

    if unknown_primary_claims:
        lines += [
            "",
            "## Unknown value in a primary claim (fail-closed)",
            "",
        ]
        for item in unknown_primary_claims:
            lines.append(
                f"- {item.get('section', '?')}: {item.get('message', item)}"
            )

    if software_versions:
        lines += ["", "## Software versions (sandbox pins)", ""]
        lines.append(
            f"- Python {software_versions.get('python', 'unknown')}"
        )
        for name, version in sorted(
            (software_versions.get("python_packages") or {}).items()
        ):
            lines.append(f"- {name} {version}")
        for name, version in sorted(
            (software_versions.get("r_packages") or {}).items()
        ):
            lines.append(f"- R {name} {version}")

    if methods_quality:
        lines += ["", "## Methods-quality checks (§3)", ""]
        lines += ["| check | done | detail |", "|---|---|---|"]
        for item in methods_quality:
            lines.append(
                f"| {item.get('check')} | {item.get('done')} | "
                f"{str(item.get('detail', ''))[:220]} |"
            )

    lines += ["", "## Invariant findings", ""]
    if findings:
        lines += ["| code | severity | message |", "|---|---|---|"]
        for finding in findings:
            code = getattr(finding, "code", "?")
            severity = getattr(finding, "severity", "?")
            message = str(getattr(finding, "message", ""))[:220].replace("|", "\\|")
            lines.append(f"| {code} | {severity} | {message} |")
    else:
        lines.append("_none_")
    lines.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path
