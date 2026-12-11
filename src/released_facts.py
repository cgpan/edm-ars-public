"""Recompute the release facts from the files the reader gets (Phase 1g 2.1).

The Phase 1f pipeline could store a check result from a source it did not
release (the I2 rollback restored checks_pre_consistency/flags_pre_consistency
after the compile-repair fallback).  Phase 1g section 2.1 makes the stored
facts a function of the released paper.tex, paper.pdf and paper.log.

This module is that function.  It reuses the production producers (finalize's
_run_checks, the PDF-level figure checks, the display labels in the released
source) and returns the facts that finalize.json stores.  It is used by

* the invariant test over the archived cells, and
* finalize itself, which records the recomputation next to the battery so a
  disagreement is visible in run_status.json.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping, Optional, Sequence

#: Facts that can be recomputed from the released files alone (or from the
#: run's own inputs: the locked spec and results.json, which the paper renders).
RECOMPUTABLE_FACTS: tuple[str, ...] = (
    "assistant_text",
    "abstract_missing_primary_result",
    "count_as_decimal",
    "code_identifier_in_prose",
    "citation_outside_bibliography",
    "placeholder_text",
    "figure_caption_mismatch",
    "figure_metadata_missing",
    "figure_caption_encoding_mismatch",
    "figure_label_collision",
    "figure_not_rendered",
    "required_display_missing",
    "latex_errors_after_repair",
    "raw_key_in_pdf",
    "unresolved_reference",
    "primary_analysis_failed",
    "transform_not_applied",
    # Phase 1g page facts (recomputed through the same producers).
    "table_overflow",
    "table_text_mismatch",
    "impossible_value",
    "identifier_in_display",
    "display_claim_false",
    "figure_audit_incomplete",
    "threshold_mismatch",
    "number_spacing",
    "software_version_mismatch",
    "pipeline_vocabulary",
    "figure_font_too_small",
    "figure_raw_code",
    "figure_numbering",
    "figure_uncited",
    "figure_degenerate",
    "figure_duplicate",
)

#: Facts that are properties of the run (model calls, environment, terminal
#: state), not of the released files; they are never recomputed here.
RUN_LEVEL_FACTS: tuple[str, ...] = (
    "battery_error",
    "check_errors",
    "finalize_error",
    "environment_missing",
    "truncated_output",
    "reference_not_verified",
    "reference_verified_share",
    "running_head_invalid",
    "claim_rule_violation",
    "critical_findings",
    "review_gate_failed",
    "review_gate_error",
    "critic_not_pass",
    "run_errors",
    "verification_disabled",
)


#: Phase 1i section 1: new OBSERVED facts (recorded, counted and reported;
#: non-blocking until the section-1 measurement rule is met: 0 labelled
#: production false positives and production-path mutation recall 1.0).  Each is
#: produced by exactly one pure function in this module, except
#: raw_identifier_in_prose, whose producer is
#: src.manuscript_checks.raw_identifier_findings (F8 folded into one fact).
PHASE1I_OBSERVED_FACTS: tuple[str, ...] = (
    "raw_identifier_in_prose",
    "number_unit_mismatch",
    "key_role_mismatch",
    "claim_number_conflict",
    "estimator_disagreement",
)

#: Phase 1i section 3 (K7): facts whose producer already emits them but which
#: finalize.FAIL_CLOSED_FINDING_CODES/result["fail_closed"] did not name, so they
#: never reached the release record.  They stay PENDING (recorded, not
#: blocking).  The producers are src.figure_checks.run_figure_checks
#: (figure_label_collision) and
#: src.figure_checks.collect_release_figure_findings (figure_encoding_conflict).
PHASE1I_PENDING_FACTS: tuple[str, ...] = (
    "figure_label_collision",
    "figure_encoding_conflict",
)

#: Every fact this module's Phase 1i section recomputes for the release record.
PHASE1I_RELEASE_RECORD_FACTS: tuple[str, ...] = (
    PHASE1I_OBSERVED_FACTS + PHASE1I_PENDING_FACTS
)


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _noop_log(_message: str) -> None:
    return None


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip().lower()


def required_main_text_displays(spec: dict) -> list[dict]:
    """The displays the release fact is about: required and in the main text.

    The assembler's display plan uses exactly this subset (the appendix displays
    are required but not part of the main text), so the recomputation uses it
    too; the released source is the placement record.
    """
    out = []
    for display in spec.get("required_displays") or []:
        if not isinstance(display, dict):
            continue
        if display.get("required", True) and display.get("main_text", True):
            out.append(display)
    return out


def _display_label(display: dict) -> str:
    kind = str(display.get("kind") or "").lower()
    prefix = "fig" if kind == "figure" else "tab"
    return "\\label{%s:%s}" % (prefix, display.get("id"))


def missing_required_displays(spec: dict, tex: str) -> list[str]:
    """Required main-text display ids with no float label in the released source."""
    missing = []
    for display in required_main_text_displays(spec):
        display_id = str(display.get("id") or "")
        if not display_id:
            continue
        if _display_label(display) not in tex:
            missing.append(display_id)
    return missing


def _observed(findings: list[dict], code: str) -> bool:
    return any(
        str(item.get("code")) == code
        and str(item.get("severity")) in ("error", "critical", "major")
        for item in findings
    )


def _run_config(output_dir: str, config: Optional[dict] = None) -> dict:
    """The config that produced the cell, when the caller did not pass one.

    The run writes config_snapshot.yaml next to its artifacts; reading it is
    reading the run's own record, never the stored fact record.  This is what
    lets the archived-cell invariant recompute the config-gated page facts.
    """
    if isinstance(config, dict) and config:
        return config
    snapshot = os.path.join(output_dir, "config_snapshot.yaml")
    try:
        import yaml  # noqa: PLC0415 - optional for the JSON-only callers

        with open(snapshot, encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    except (OSError, ValueError, ImportError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _recompute_transform_not_applied(tex: str, transforms: Any) -> Optional[bool]:
    """Recompute the transformation-chain fact from the released source.

    The recorded chain names its final sha256 and the fingerprints that were
    still alive; both are checkable against paper.tex.  A chain that recorded
    no steps, or whose record is absent, is not recomputable here (None).
    """
    if not isinstance(transforms, dict):
        return None
    steps = transforms.get("steps")
    if not isinstance(steps, list) or not steps:
        return None
    if transforms.get("broken"):
        return True
    final_sha = str(transforms.get("final_sha256") or "")
    if final_sha and _sha256_text(tex) != final_sha:
        return True
    normalised = _norm(tex)
    for item in transforms.get("alive_fingerprints") or []:
        if not isinstance(item, dict):
            continue
        value = _norm(str(item.get("text") or ""))
        if value and value not in normalised:
            return True
    return False


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def recompute_fail_closed(
    output_dir: str,
    config: Optional[dict] = None,
    spec: Optional[dict] = None,
    transforms: Optional[dict] = None,
) -> dict:
    """Recompute the release facts from the released files.

    Returns {fact: bool | None}; None means "not recomputable for this cell"
    (no paper.pdf, no paper.log, or no recorded transform chain).  Callers
    compare only the non-None values.  The page facts the 1g promotion made
    fail-closed are recomputed through the same producer finalize runs, and
    transform_not_applied is recomputed from the released source against the
    chain's recorded fingerprints (J21/J29).
    """
    from src import finalize as finalize_module

    config = _run_config(output_dir, config)
    results = _read_json(os.path.join(output_dir, "results.json"))
    data_report = _read_json(os.path.join(output_dir, "data_report.json"))
    spec = spec if isinstance(spec, dict) and spec else _read_json(
        os.path.join(output_dir, "research_spec.json")
    )
    tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
    pdf = os.path.join(output_dir, "paper.pdf")
    log_path = os.path.join(output_dir, "paper.log")

    flags: dict[str, Any] = {}

    # 1. The deterministic content checks, on the released source.  The same
    #    producer the release battery calls, so the two can never drift.
    # Batch 41: a recompute writes nothing into the released folder it reads
    # (the suite rewrote methods_checks.json in 17 recorded runs this way).
    checks, check_flags, _unavailable, _errors = finalize_module._run_checks(
        output_dir, config, tex, results, data_report, _noop_log, write_records=False
    )
    for code in (
        "assistant_text",
        "abstract_missing_primary_result",
        "count_as_decimal",
        "code_identifier_in_prose",
        "citation_outside_bibliography",
        "placeholder_text",
        "figure_caption_mismatch",
        "figure_metadata_missing",
        "figure_caption_encoding_mismatch",
        "figure_label_collision",
    ):
        if code in check_flags:
            flags[code] = bool(check_flags[code])

    # 2. Required displays: the SAME single producer finalize and the smoke
    #    gate use (Phase 1h section 3 / J1/J19), on the released artifacts.
    if isinstance(spec, dict) and spec:
        try:
            from src.figure_checks import required_display_status

            flags["required_display_missing"] = bool(
                required_display_status(output_dir, spec).get("missing")
            )
        except Exception:  # noqa: BLE001 - an unavailable producer is not clean
            flags["required_display_missing"] = None
    else:
        flags["required_display_missing"] = None

    # 2b. The page checks, through the same producer entry point the release
    #     battery uses.  Every fail-closed finding code is recomputed (the 1g
    #     tree recomputed only the observed-only codes, so the seven promoted
    #     facts and the two observed-once-promoted facts were never checked --
    #     J29).  When the producers cannot run the facts are not recomputable
    #     here; finalize's own battery records that as check_battery_error.
    observed_codes = set(finalize_module.FAIL_CLOSED_FINDING_CODES)
    page_flags: dict[str, Optional[bool]] = {}
    try:
        # Batch 41 (its review): the fact-role producer writes fact_sheet.json
        # unless told not to; a recompute writes nothing.
        page_findings, page_unavailable, page_errors = (
            finalize_module._collect_page_checks(output_dir, config, tex, results, write_records=False)
        )
    except Exception:  # noqa: BLE001 - recomputation must not crash the caller
        page_findings, page_unavailable, page_errors = [], ["recompute"], []
    if not page_unavailable and not page_errors:
        observed = {
            str(item.get("code") or "")
            for item in page_findings
            if str(item.get("severity") or "") in ("error", "critical", "major")
        }
        for code in observed_codes:
            page_flags[code] = code in observed
    else:
        for code in observed_codes:
            page_flags[code] = None

    # 3. The PDF-based facts.
    if os.path.exists(pdf):
        text, _pages = finalize_module._extract_pdf_text(pdf)
        try:
            figure_findings, _figure_unavailable, _figure_error = (
                finalize_module._collect_figure_pdf_checks(
                    output_dir, spec, include_required_displays=False
                )
            )
        except Exception:  # noqa: BLE001 - recomputation must not crash the caller
            figure_findings = []
        for figure_code in (
            "figure_not_rendered",
            "figure_duplicate",
            "figure_degenerate",
            "figure_label_collision",
            "figure_caption_encoding_mismatch",
        ):
            flags[figure_code] = _observed(figure_findings, figure_code)
        flags["raw_key_in_pdf"] = False
        flags["unresolved_reference"] = False
        try:
            from src.pdf_integrity import check_pdf

            checked = check_pdf(
                pdf,
                log_path=log_path if os.path.exists(log_path) else None,
                prefixes=finalize_module._numbers_key_prefixes_for_pdf(output_dir),
            ).to_dict()
            flags["raw_key_in_pdf"] = bool(checked.get("raw_key_occurrences"))
            flags["unresolved_reference"] = bool(checked.get("unresolved_reference"))
        except Exception:  # noqa: BLE001 - an unavailable detector is recorded as best effort
            pass
    else:
        flags["figure_not_rendered"] = None
        flags["raw_key_in_pdf"] = None
        flags["unresolved_reference"] = None

    # 4. LaTeX errors in the final log; a released compile has none.
    if os.path.exists(log_path):
        log_text = _read_text(log_path) or ""
        from src.latex_repair import parse_log_errors

        flags["latex_errors_after_repair"] = bool(
            parse_log_errors(log_text, limit=1000)
        )
    else:
        flags["latex_errors_after_repair"] = None

    # 5. The locked spec's primary analysis against the run's own results.
    try:
        from src.release import primary_analysis_status

        primary = primary_analysis_status(spec if isinstance(spec, dict) else {}, results)
        flags["primary_analysis_failed"] = bool(primary.get("failed"))
    except Exception:  # noqa: BLE001 - release.py always ships; keep best effort
        flags["primary_analysis_failed"] = None

    # 6. The transformation chain: the recorded alive fingerprints and the
    #    final sha256 must still be the released source (J21/J29).
    flags["transform_not_applied"] = _recompute_transform_not_applied(tex, transforms)

    # Page-producer facts join only where no earlier section already recomputed
    # the same code (the same producer computed it): a page producer that does
    # not emit required_display_missing must never overwrite that fact with
    # False. An unavailable page battery leaves its codes unknown (None).
    for code, value in page_flags.items():
        if flags.get(code) is None:
            flags[code] = value

    # Phase 1h round-1 F2: only FAIL-CLOSED codes participate in the J20
    # stored-vs-recomputed comparison. Pending/advisory codes (e.g.
    # figure_label_collision) are produced and recorded, but finalize keeps a
    # permanent False placeholder for them (they are not in
    # FAIL_CLOSED_FINDING_CODES), so comparing them always disagrees and a
    # round-1 cell got a false fact_recompute_mismatch. The J20 intent is about
    # facts the release decision blocks on; those all come from one list.
    from src.release import CANONICAL_FAIL_CLOSED_ON

    fail_closed = set(CANONICAL_FAIL_CLOSED_ON)
    codes = [code for code in RECOMPUTABLE_FACTS if code in fail_closed]
    for code in finalize_module.FAIL_CLOSED_FINDING_CODES:
        if code in fail_closed and code not in codes:
            codes.append(code)
    return {code: flags.get(code) for code in codes}


def compare_with_stored(output_dir: str, config: Optional[dict] = None) -> dict:
    """Compare the recomputed facts with the stored finalize.json facts.

    Returns {"cell", "compared", "mismatches": [{fact, stored, recomputed}]}.
    Only facts with a non-None recomputation are compared; run-level facts are
    listed as not recomputable instead of silently omitted.
    """
    stored_record = _read_json(os.path.join(output_dir, "finalize.json"))
    stored = {
        str(code): bool(value)
        for code, value in (stored_record.get("fail_closed") or {}).items()
    }
    recomputed = recompute_fail_closed(
        output_dir, config, transforms=stored_record.get("transforms")
    )
    compared = []
    mismatches = []
    for code, value in recomputed.items():
        if value is None:
            continue
        if code not in stored:
            continue
        compared.append(code)
        if bool(stored[code]) != bool(value):
            mismatches.append(
                {"fact": code, "stored": bool(stored[code]), "recomputed": bool(value)}
            )
    return {
        "cell": os.path.basename(os.path.normpath(output_dir)),
        "compared": compared,
        "not_recomputable": [code for code in recomputed if recomputed.get(code) is None],
        "mismatches": mismatches,
    }


def compare_facts(
    output_dir: str,
    stored_flags: dict,
    config: Optional[dict] = None,
    spec: Optional[dict] = None,
    transforms: Optional[dict] = None,
) -> dict:
    """Compare recomputed facts with a flag mapping finalize is about to store."""
    stored = {str(code): bool(value) for code, value in (stored_flags or {}).items()}
    recomputed = recompute_fail_closed(output_dir, config, spec, transforms)
    compared = []
    mismatches = []
    for code, value in recomputed.items():
        if value is None or code not in stored:
            continue
        compared.append(code)
        if bool(stored[code]) != bool(value):
            mismatches.append(
                {"fact": code, "stored": bool(stored[code]), "recomputed": bool(value)}
            )
    return {
        "cell": os.path.basename(os.path.normpath(output_dir)),
        "compared": compared,
        "not_recomputable": [code for code in recomputed if recomputed.get(code) is None],
        "mismatches": mismatches,
    }


# ---------------------------------------------------------------------------
# Phase 1i section 1 / section 3 (K7): observed-fact producers
# ---------------------------------------------------------------------------
#
# Each producer below is PURE over the recorded artifacts it is handed: the
# released paper.tex, the released numbers.tex (which carries each key's
# rendered value, its [class] and its label), the recorded figure sidecars and
# results.json.  None of them re-runs a model, calls a model, or writes a file.
# They are the production functions the Phase 1i tests run on the recorded
# round-2 cells.
#
# Wiring (integrator): collect_observed_fact_findings() has the same keyword
# signature as every other finalize page producer, so
#
#   finalize._PAGE_CHECK_PRODUCERS["observed_facts"] = (
#       "src.released_facts", "collect_observed_fact_findings")
#   config verification.finalize.page_checks += ["observed_facts"]
#
# and every code in PHASE1I_OBSERVED_FACTS + PHASE1I_PENDING_FACTS must be named
# by finalize.FAIL_CLOSED_FINDING_CODES (so _flag_findings records it), by
# finalize.OBSERVED_ONLY_FACT_CODES (so a recorded fact does not make finalize
# non-ok) and by release.SIGNAL_ORDER (so the release decision can name it).
# recompute_observed_facts() is the release-record recomputation for those
# facts; it is deliberately separate from recompute_fail_closed(), whose J20
# comparison must stay fail-closed-only (Phase 1h round-1 F2).

_B = chr(92)
_VAL_OPEN = _B + "val{"


def _rx(pattern: str) -> str:
    """A regex in which '~' stands for one backslash."""
    return pattern.replace("~", _B)


#: A key or label that names a percentage quantity
#: (data_report.missingness_summary.*.pct_missing).
_PERCENT_KEY_RE = re.compile(
    _rx("(?:^|[._])(?:pct|percent|percentage)(?:[._]|$)"), re.IGNORECASE
)
#: A key or label that names a difference (a contrast between two estimates).
#: "smd" is a standardized MEAN DIFFERENCE: the round-1 cells print "the
#: socio-economic composite differed by val{...pre_adjustment_smd.X1SES}" and
#: "School sector differed by val{...pre_adjustment_smd.X1CONTROL_Public}", and
#: the bound key is the difference itself.  Treating smd as a non-difference
#: key produced three key_role_mismatch and one claim_number_conflict false
#: positives on x4college/ho_cau round 1.
_DIFFERENCE_KEY_RE = re.compile(
    _rx(
        "(?:^|[._])(?:delta|diff|difference|change|contrast|smd|std_diff|"
        "imbalance|gap)(?:[._]|$)"
    ),
    re.IGNORECASE,
)
#: A key or label that names a sample size / count in words rather than the
#: numeric kind: "an effective sample size of val{results.estimates.M3.weight_ess}"
#: is an n, even though the key's recorded class is general.
_COUNT_KEY_RE = re.compile(
    _rx("sample~s+size|effective~s+sample|~bess~b|~bcount~b|number~s+of"),
    re.IGNORECASE,
)
#: A key or label that names an interval bound.
_INTERVAL_KEY_RE = re.compile(
    _rx("(?:^|[._])(?:ci|interval|lower|upper)(?:[._]|$)"), re.IGNORECASE
)
#: A key or label that names a threshold/cutoff.  A sentence that says
#: "threshold" and binds some other quantity is the K5 defect (x4college's .04
#: balance-threshold sentence bound to smd_max_post, while the figure draws .1).
_THRESHOLD_KEY_RE = re.compile("thresh|cutoff|cut_off|critical", re.IGNORECASE)
_THRESHOLD_ROLE_RE = re.compile("threshold|cutoff|cut-off", re.IGNORECASE)
#: A threshold/cutoff role word bound to the key on either side.  Adjacency is
#: what makes it a binding: "with a threshold of val{...}" / "val{...} balance
#: threshold".  A threshold named in a later clause is not a binding.
_THRESHOLD_BEFORE_RE = re.compile(
    _rx("(?:threshold|cutoff|cut-off)~s+(?:of|for|is|=|:|at)~s*$"), re.IGNORECASE
)
_THRESHOLD_AFTER_RE = re.compile(
    _rx("^~s*(?:[a-z][a-z-]*~s+)?(?:threshold|cutoff|cut-off)~b"), re.IGNORECASE
)
#: A sentence that introduces an interval immediately before a key.
_INTERVAL_BEFORE_RE = re.compile(
    _rx("(?:confidence~s+interval|interval|CI)~s*(?:of|=|:|is)?~s*~[?~s*$"),
    re.IGNORECASE,
)
#: A sentence that names an n immediately before a key.
_N_BEFORE_RE = re.compile(
    _rx(
        "(?:~bn~s*=~s*|~bN~s*=~s*|sample~s+size~s*(?:of|=|:)?~s*)~s*$"
    )
)
#: A sentence that names a DIFFERENCE before a key.  Widen/narrow are NOT
#: difference roles: a widening sentence binds the interval's own endpoints
#: ("Resampling whole school clusters widened that interval to [ci_lower,
#: ci_upper]" -- ho_pred round-2 L346), which is the correct kind for an
#: interval statement, not a mismatch.  The stated-change form that does need a
#: difference key is handled separately by claim_number_conflict.
_DIFFERENCE_ROLE_RE = re.compile(
    _rx("differ(?:s|ed)?~b[^.]{0,40}$"), re.IGNORECASE
)
#: Batch 66 (O3(b), generated runs only): the difference word must sit in the
#: key's own clause -- "allowed loadings and thresholds to differ freely across
#: gender, had a CFI of val{...}" binds no difference to the CFI.
_DIFFERENCE_ROLE_CLAUSE_RE = re.compile(
    _rx("differ(?:s|ed)?~b[^.,;:]{0,40}$"), re.IGNORECASE
)
_COUNT_WORDS: dict[str, int] = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "both": 2,
}


def _phase1i_finding(
    code: str, message: str, *, where: str = "", snippet: str = ""
) -> dict[str, Any]:
    """One release-collector finding (the shape finalize's battery merges)."""
    return {
        "code": code,
        "severity": "major",
        "message": str(message),
        "where": str(where),
        "snippet": re.sub(_rx("~s+"), " ", str(snippet or ""))[:240],
        "source": "released_facts",
    }


def _rendered_value(rendered: Any) -> Optional[float]:
    """A numbers.tex rendered macro value as a float (None when not numeric)."""
    text = str(rendered or "").strip()
    if not text:
        return None
    text = text.replace(_B + "ensuremath{-}", "-")
    text = re.sub(_rx("~~ensuremath~{(.)~}"), _B + "1", text)
    text = text.replace("{,}", "").replace("$", "").replace(",", "")
    match = re.search(_rx("-?(?:~d+(?:~.~d+)?|~.~d+)"), text)
    if match is None:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def numbers_tex_entries(numbers_tex: str) -> dict[str, dict[str, Any]]:
    """The recorded key -> {source, kind, label, rendered, value} map.

    numbers.tex (src/numbers.py render_macros) writes two lines per key: a
    header comment with the source path, the [class] and the label, then the
    num@ macro definition with the rendered value.  Parsed line by line so the
    LaTeX backslashes never need a regex.
    """
    entries: dict[str, dict[str, Any]] = {}
    lines = str(numbers_tex or "").splitlines()
    for index, header in enumerate(lines):
        if not header.startswith("% "):
            continue
        if index + 1 >= len(lines):
            continue
        definition = lines[index + 1]
        marker = "num@"
        start = definition.find(marker)
        if start < 0:
            continue
        key_start = start + len(marker)
        key_end = definition.find(_B + "endcsname", key_start)
        if key_end < 0:
            continue
        key = definition[key_start:key_end].strip()
        if not key:
            continue
        rendered_start = definition.find("{", key_end)
        rendered_end = definition.rfind("}")
        if rendered_start < 0 or rendered_end <= rendered_start:
            continue
        rendered = definition[rendered_start + 1:rendered_end].strip()
        kind = ""
        label = ""
        # The label's own text can carry square brackets (a registry label like
        # "[X1 Parents'/guardians' highest level of education]"), so read the
        # FIRST [class] and the FIRST parenthetical after it, not the last.
        kind_start = header.find("[")
        kind_end = header.find("]", kind_start + 1) if kind_start >= 0 else -1
        label_start = header.find("(", kind_end + 1) if kind_end >= 0 else -1
        label_end = header.rfind(")")
        if kind_start >= 0 and kind_end > kind_start:
            kind = header[kind_start + 1:kind_end].strip()
        if label_start >= 0 and label_end > label_start:
            label = header[label_start + 1:label_end].strip()
        source = header[2:]
        header_stop = source.find("  [")
        if header_stop >= 0:
            source = source[:header_stop]
        entries[key] = {
            "source": source.strip(),
            "kind": kind.lower(),
            "label": label,
            "rendered": rendered,
            "value": _rendered_value(rendered),
        }
    return entries


def _paper_lines(tex: str) -> list[tuple[str, int]]:
    """(line, 1-based line number) for reader-visible source lines.

    A LaTeX comment is not reader-visible prose (the 1j rounds bound numbers
    inside commented-out sentences); comment lines are dropped.
    """
    out: list[tuple[str, int]] = []
    for number, line in enumerate(str(tex or "").splitlines(), start=1):
        if line.lstrip().startswith("%"):
            continue
        out.append((line, number))
    return out


def _val_spans(text: str) -> list[tuple[str, int, int]]:
    """(key, start, end) for every val{key} citation; end is past the brace."""
    spans: list[tuple[str, int, int]] = []
    cursor = 0
    source = str(text or "")
    while True:
        start = source.find(_VAL_OPEN, cursor)
        if start < 0:
            break
        key_start = start + len(_VAL_OPEN)
        key_end = source.find("}", key_start)
        if key_end < 0:
            break
        spans.append((source[key_start:key_end].strip(), start, key_end + 1))
        cursor = key_end + 1
    return spans


def _blank_val_spans(text: str) -> str:
    """The text with every val{...} span replaced by one space each."""
    output: list[str] = []
    cursor = 0
    for _key, start, end in _val_spans(text):
        output.append(text[cursor:start])
        output.append(" ")
        cursor = end
    output.append(text[cursor:])
    return "".join(output)


def _printed_occurrences(full_text: str, rendered: str) -> int:
    """Times a rendered number is printed as a standalone token in the prose.

    The val{...} spans are blanked first: the question is how many times a
    reader meets the same printed number outside the macro, which is what makes
    "differ by less than .84" a stated change between two values that print the
    same.
    """
    rendered = str(rendered or "").strip()
    if not rendered:
        return 0
    blanked = _blank_val_spans(full_text)
    pattern = re.compile(
        _rx("(?<![~d.])") + re.escape(rendered) + _rx("(?![~d])")
    )
    return len(pattern.findall(blanked))


def _printed_value_occurrences(
    full_text: str, entries: Mapping[str, dict[str, Any]], rendered: str
) -> int:
    """How many times one printed value meets the reader.

    A value printed through a key counts too: psy_hsls prints both alpha
    estimates as val{cronbach_alpha} (the same key twice), and the point of the
    "differ by less than .84" sentence is that the change is between two
    numbers the paper prints as .84.
    """
    count = _printed_occurrences(full_text, rendered)
    for key, _start, _end in _val_spans(full_text):
        entry = entries.get(key)
        if entry is None:
            continue
        if str(entry.get("rendered") or "").strip() == str(rendered or "").strip():
            count += 1
    return count


def _line_of(full_text: str, offset: int) -> int:
    return full_text.count(chr(10), 0, max(0, offset)) + 1


def _interval_values(
    source: str, entries: Mapping[str, dict[str, Any]]
) -> list[tuple[float, float]]:
    """Numeric intervals a text span prints, resolving val keys via numbers.tex."""
    intervals: list[tuple[float, float]] = []
    for match in re.finditer(_rx("~[([^~[~]]{0,120})~]"), str(source or "")):
        raw = match.group(1)
        values: list[float] = []
        for key, _start, _end in _val_spans(raw):
            entry = entries.get(key)
            if entry is None or entry.get("value") is None:
                continue
            values.append(float(entry["value"]))
        for token in re.findall(
            _rx("(?<![~w.])-?(?:~d+(?:~.~d+)?|~.~d+)"), _blank_val_spans(raw)
        ):
            try:
                values.append(float(token))
            except ValueError:
                continue
        if len(values) == 2:
            intervals.append((values[0], values[1]))
    return intervals


def _estimates_with_ci(results: Any) -> list[tuple[str, float, float]]:
    """(name, ci_lower, ci_upper) for every recorded causal estimate."""
    if not isinstance(results, Mapping):
        return []
    estimates = results.get("estimates")
    if not isinstance(estimates, Mapping):
        return []
    rows: list[tuple[str, float, float]] = []
    for name, entry in estimates.items():
        if not isinstance(entry, Mapping):
            continue
        lower = entry.get("ci_lower")
        upper = entry.get("ci_upper")
        if isinstance(lower, bool) or isinstance(upper, bool):
            continue
        if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
            continue
        rows.append((str(name), float(lower), float(upper)))
    return rows


# ---------------------------------------------------------------------------
# number_unit_mismatch (K4): the printed class contradicts the key's unit
# ---------------------------------------------------------------------------


def number_unit_mismatch_findings(tex: str, numbers_tex: str) -> list[dict[str, Any]]:
    """K4: a printed value whose class contradicts its key's unit.

    Two recorded forms, both on the x4college round-2 paper (p. 16):

    * a [bounded] key rendered above 1 -- "Parents' education is missing for
      18.28 of students" (a percentage value on the 0-100 scale, printed under
      the class that means "cannot exceed 1");
    * a percentage key rendered as a proportion -- "The socioeconomic
      composite is missing for .01 of students" (0.0072%, one student in
      13,925, printed with no percent sign).

    Both are OBSERVED facts: recorded and reported, non-blocking until the
    section-1 measurement rule is met.

    Phase 1i FP audit on the four recorded r2 released papers: a class-only
    disagreement with no printed unit is NOT a reader-visible unit defect.
    The r2 corpus showed the two systematic false-positive classes this rule
    now excludes:

    * a percentage value above 1 printed WITH its unit ("1.04% on the
      excellence item", psy_hsls p. 15; "8.11 percent of records", ho_pred
      p. 13): the [bounded] class in numbers.tex is wrong, but the page is
      right, so a label auditor would call the hit false;
    * a non-percentage key mis-classed [bounded] and printed above 1 (the GRM
      test-information values 5.98/14.13/1.60, psy_hsls p. 24; test
      information carries no unit): again a record-class defect, not a visible
      unit error.

    The rule therefore fires only for a PERCENTAGE key whose printed value
    lacks the percent sign.  True r2 fixtures kept: x4college p. 16
    ("18.28 of students", ".01 of students") and paired p. 16 ("8.23 and 8.23
    of the analytic sample").
    """
    entries = numbers_tex_entries(numbers_tex)
    if not entries:
        return []
    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for line, line_number in _paper_lines(tex):
        for key, start, end in _val_spans(line):
            entry = entries.get(key)
            if entry is None or entry.get("value") is None:
                continue
            value = float(entry["value"])
            rendered = str(entry["rendered"])
            # Phase 1i round-1 FPs: numbers.tex now renders a [percent] key WITH
            # its unit ("0.02\%", "0.40\%"), so the page prints the percent sign
            # even though paper.tex carries no separate "\%".  A rendered value
            # that already carries the unit cannot be a unit mismatch.
            if "%" in rendered or "percent" in rendered.lower():
                continue
            where = "paper.tex L" + str(line_number)
            snippet = line[max(0, start - 120):end + 80]
            percent_key = _PERCENT_KEY_RE.search(key) or _PERCENT_KEY_RE.search(
                str(entry.get("label") or "")
            )
            if not percent_key:
                continue
            after = line[end:end + 16]
            before = line[max(0, start - 24):start]
            if "%" in after[:4] or "percent" in (after + before).lower():
                continue
            if entry["kind"] == "bounded" and value > 1.0 + 1e-9:
                marker = (key, "bounded")
                if marker in seen:
                    continue
                seen.add(marker)
                findings.append(
                    _phase1i_finding(
                        "number_unit_mismatch",
                        "percentage key " + repr(key) + " renders " + repr(rendered)
                        + " under the bounded class with no percent sign; the value "
                        "is on the 0-100 scale, so a reader takes it for "
                        + repr(rendered) + " out of 1 (a percentage printed as a "
                        "bounded proportion)",
                        where=where,
                        snippet=snippet,
                    )
                )
                continue
            if entry["kind"] != "percentage" and 0.0 < value <= 1.0:
                marker = (key, "proportion")
                if marker in seen:
                    continue
                seen.add(marker)
                findings.append(
                    _phase1i_finding(
                        "number_unit_mismatch",
                        "percentage key " + repr(key) + " renders " + repr(rendered)
                        + " with no percent sign; a reader takes it as "
                        + repr(rendered) + " (a percentage printed as a proportion)",
                        where=where,
                        snippet=snippet,
                    )
                )
    return findings


# ---------------------------------------------------------------------------
# key_role_mismatch (K5): a role word is bound to a key of another kind
# ---------------------------------------------------------------------------


def key_role_mismatch_findings(tex: str, numbers_tex: str) -> list[dict[str, Any]]:
    """K5: a sentence names a role and the bound key is a different quantity.

    Recorded fixture: x4college round-2 paper.tex L359 -- "well inside the
    val{results.balance_diagnostics.M2.smd_max_post} balance threshold" binds
    *threshold* to the maximum post-adjustment SMD itself, while the balance
    threshold the figure draws is 0.1.  Also psy_hsls L511 binds the difference
    role ("alpha estimates differ by less than val{...cronbach_alpha}") to an
    alpha.

    Roles implemented: threshold/cutoff, interval, n/sample size, difference.
    """
    entries = numbers_tex_entries(numbers_tex)
    if not entries:
        return []
    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for line, line_number in _paper_lines(tex):
        for key, start, end in _val_spans(line):
            entry = entries.get(key)
            if entry is None:
                continue
            label = str(entry.get("label") or "")
            before = line[max(0, start - 90):start]
            after = line[end:end + 90]
            where = "paper.tex L" + str(line_number)
            snippet = line[max(0, start - 140):end + 100]

            # A role word is BOUND to the key only when it sits immediately
            # next to it: "with a threshold of val{...}" or "val{...} balance
            # threshold".  A sentence that merely mentions a threshold a clause
            # later ("val{rmsea}, above the .06 threshold") is the value being
            # compared, not a role assigned to the key.
            threshold_role = bool(
                _THRESHOLD_BEFORE_RE.search(before[-40:])
                or _THRESHOLD_AFTER_RE.search(after)
            )
            if threshold_role and not (
                _THRESHOLD_KEY_RE.search(key) or _THRESHOLD_KEY_RE.search(label)
            ):
                marker = (key, "threshold")
                if marker not in seen:
                    seen.add(marker)
                    findings.append(
                        _phase1i_finding(
                            "key_role_mismatch",
                            "a threshold/cutoff sentence binds " + repr(key) + " ("
                            + (label or entry["source"]) + "), which is not a "
                            "threshold; the key is the value being compared, not "
                            "the balance line it is compared with",
                            where=where,
                            snippet=snippet,
                        )
                    )
                continue

            if _INTERVAL_BEFORE_RE.search(before[-48:]) and not (
                _INTERVAL_KEY_RE.search(key) or _INTERVAL_KEY_RE.search(label)
            ):
                marker = (key, "interval")
                if marker not in seen:
                    seen.add(marker)
                    findings.append(
                        _phase1i_finding(
                            "key_role_mismatch",
                            "an interval sentence binds " + repr(key) + " ("
                            + (label or entry["source"])
                            + "), which is not an interval bound",
                            where=where,
                            snippet=snippet,
                        )
                    )
                continue

            if (
                _N_BEFORE_RE.search(before[-24:])
                and entry["kind"] != "count"
                and not _COUNT_KEY_RE.search(key + " " + label)
            ):
                marker = (key, "n")
                if marker not in seen:
                    seen.add(marker)
                    findings.append(
                        _phase1i_finding(
                            "key_role_mismatch",
                            "a sentence that names an n binds " + repr(key) + " ("
                            + (label or entry["source"]) + "), recorded as a "
                            + repr(entry["kind"]) + " quantity, not a count",
                            where=where,
                            snippet=snippet,
                        )
                    )
                continue

            from src import registry_resolver as _rr_b66

            diff_role_re = (
                _DIFFERENCE_ROLE_CLAUSE_RE if _rr_b66.active() is not None else _DIFFERENCE_ROLE_RE
            )
            if diff_role_re.search(before[-80:]) and not (
                _DIFFERENCE_KEY_RE.search(key) or _DIFFERENCE_KEY_RE.search(label)
            ):
                marker = (key, "difference")
                if marker not in seen:
                    seen.add(marker)
                    findings.append(
                        _phase1i_finding(
                            "key_role_mismatch",
                            "a stated difference names " + repr(key) + " ("
                            + (label or entry["source"])
                            + "), which is not a difference quantity",
                            where=where,
                            snippet=snippet,
                        )
                    )
    return findings


# ---------------------------------------------------------------------------
# claim_number_conflict (K2/K5): a claim the printed/recorded numbers refute
# ---------------------------------------------------------------------------


def _dif_facet_ns(results: Any) -> set[int]:
    """Every n a recorded DIF block analyses, per facet and per group sum."""
    found: set[int] = set()
    if not isinstance(results, Mapping):
        return found
    measurement = results.get("measurement_results")
    if not isinstance(measurement, Mapping):
        return found
    for block_name, block in measurement.items():
        if not str(block_name).lower().endswith("dif"):
            continue
        if not isinstance(block, Mapping):
            continue
        for _facet, data in block.items():
            if not isinstance(data, Mapping):
                continue
            n = data.get("n")
            if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0:
                found.add(int(n))
            groups = data.get("groups")
            if isinstance(groups, Mapping):
                # A "nan"/missing row in the recorded groups is students
                # excluded from the facet, not part of the analyzed n (the
                # psy_hsls SES-extremes facet records the three middle
                # quintiles as nan; the analyzed extremes are 7,694).
                counts = [
                    int(value)
                    for group_name, value in groups.items()
                    if str(group_name).strip().lower()
                    not in ("nan", "none", "missing", "")
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and value > 0
                ]
                if counts:
                    found.add(sum(counts))
    return found


def _recorded_difference_intervals(
    entries: Mapping[str, dict[str, Any]]
) -> list[tuple[str, float, float]]:
    """(key, lower, upper) for every recorded difference interval."""
    intervals: list[tuple[str, float, float]] = []
    for key, entry in entries.items():
        if not _DIFFERENCE_KEY_RE.search(key):
            continue
        if not re.search(_rx("ci_(?:lower|low|lo)$|_(?:lower|low|lo)$"), key):
            continue
        prefix = re.sub(_rx("(?:ci_)?(?:lower|low|lo)$"), "", key)
        for candidate in (prefix + "ci_upper", prefix + "upper", prefix + "hi"):
            other = entries.get(candidate)
            if other is None or other.get("value") is None:
                continue
            lower = entry.get("value")
            if lower is None:
                break
            intervals.append((key, float(lower), float(other["value"])))
            break
    return intervals


def _sentence_containing(full_text: str, offset: int, limit: int = 400) -> str:
    """The sentence around a character offset (deterministic, rough)."""
    start = full_text.rfind(". ", 0, offset)
    start = 0 if start < 0 else start + 2
    end = full_text.find(". ", offset)
    end = len(full_text) if end < 0 else end + 1
    return full_text[start:min(end, start + limit)]


def claim_number_conflict_findings(
    tex: str,
    numbers_tex: str = "",
    sidecars: Sequence[Mapping[str, Any]] = (),
    results: Any = None,
    data_report: Any = None,
    output_dir: Any = "",
    spec: Any = None,
) -> list[dict[str, Any]]:
    """K2/K5: summaries, changes and comparisons a printed number refutes.

    Forms recorded on the named round-2 cells:

    * a summary of several estimates that does not hold for each -- x4college
      L447: "Across the five estimators, four place the average effect ...
      with intervals that exclude zero", while the regression-adjustment and
      forest intervals include zero (3 of 5, not 4);
    * a stated change between two values that print the same -- psy_hsls L511:
      the two alpha estimates print .84 and .84, and "differ by less than
      val{...cronbach_alpha}" (an alpha printed .84, not a difference);
    * an empty printed range -- ho_pred L432: "from .96 for elastic net to .96
      for XGBoost";
    * a figure note that gives one n for several facets -- psy_hsls Figure 2
      records n = 19,125 for both facets, while the recorded DIF analyses use
      18,472 and 7,694;
    * a distinguishability claim whose recorded difference interval includes
      zero -- ho_pred L430 ("The interval excludes zero, so the two models are
      statistically distinguishable") while the recorded delta-AUC interval
      [-.001, .003] includes zero;
    * a stated widening whose two printed intervals are identical -- paired
      L499 ("Clustering widened the interval", both intervals print [.78, .84]).

    OBSERVED fact: recorded and reported, non-blocking until measured.
    """
    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    # Keep the source line numbers identical to paper.tex: blank the comment
    # lines instead of dropping them, so "paper.tex L430" points at L430.
    source_lines = str(tex or "").splitlines()
    full_text = chr(10).join(
        "" if line.lstrip().startswith("%") else line for line in source_lines
    )
    entries = numbers_tex_entries(numbers_tex)

    def add(marker: tuple[str, str], message: str, *, where: str, snippet: str) -> None:
        if marker in seen:
            return
        seen.add(marker)
        findings.append(
            _phase1i_finding(
                "claim_number_conflict", message, where=where, snippet=snippet
            )
        )

    if full_text:
        # 1. a counted summary of estimator intervals that exclude zero.
        rows = _estimates_with_ci(results)
        if rows:
            excluding = [name for name, lower, upper in rows if lower > 0 or upper < 0]
            including = [
                name for name, lower, upper in rows if not (lower > 0 or upper < 0)
            ]
            stated_matches: list[tuple[int, int, str]] = []
            for pattern in (
                _rx(
                    "~b(two|three|four|five|six|all|both)~s+of~s+the~s+"
                    "(?:[a-z]+~s+)?estimators?~b"
                ),
                _rx("~b(two|three|four|five|six|all|both)~s+(?:place|show|report|have)~b"),
            ):
                for match in re.finditer(pattern, full_text, re.IGNORECASE):
                    word = match.group(1).lower()
                    stated = len(rows) if word == "all" else _COUNT_WORDS.get(word)
                    if stated is None:
                        continue
                    sentence = _sentence_containing(full_text, match.start())
                    if "exclude zero" not in sentence.lower():
                        continue
                    stated_matches.append((stated, match.start(), word))
            for stated, offset, word in stated_matches:
                if stated <= len(excluding):
                    continue
                add(
                    ("estimators", word),
                    str(stated) + " estimator intervals are said to exclude zero, "
                    "but only " + str(len(excluding)) + " of " + str(len(rows))
                    + " recorded estimator intervals exclude zero; "
                    + ", ".join(including) + " include zero",
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )

        # 2. an empty printed range ("from .96 ... to .96").
        for match in re.finditer(
            _rx(
                "from~s+~~val~{([^}]+)~}~s+for~b[^.]{0,180}?to~s+"
                "~~val~{([^}]+)~}~s+for~b"
            ),
            full_text,
        ):
            first = entries.get(match.group(1).strip())
            second = entries.get(match.group(2).strip())
            if (
                first is not None
                and second is not None
                and first.get("value") is not None
                and second.get("value") is not None
                and float(first["value"]) == float(second["value"])
            ):
                offset = match.start()
                add(
                    ("range", str(first["rendered"])),
                    "the printed range runs from " + repr(first["rendered"])
                    + " to " + repr(second["rendered"])
                    + ": an empty range, because both endpoints print the same value",
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=match.group(0),
                )

        # 3. a stated change bound to a value that is not a difference and that
        #    the two compared estimates both print.
        for match in re.finditer(
            _rx(
                "(?:differ(?:s|ed)?|widen(?:ed|s)?|narrow(?:ed|s)?)~s+by~s+"
                "(?:less~s+than~s+|at~s+most~s+|no~s+more~s+than~s+)?"
                "~~val~{([^}]+)~}"
            ),
            full_text,
            re.IGNORECASE,
        ):
            key = match.group(1).strip()
            entry = entries.get(key)
            if entry is None:
                continue
            # Phase 1i round-1 FP (x4college L378): "School sector differed by
            # <SMD>, student sex by <SMD>, and ... by <SMD>" is a list of
            # per-covariate differences, not a change between two estimates.
            # Two list items may legitimately print the same value.  A sentence
            # with two or more " by " bindings is an enumeration, not a stated
            # change; the stated-change rule needs the two-estimate form
            # ("differ by less than X", "widened from X to Y").
            sentence = _sentence_containing(full_text, match.start())
            if sentence.count(" by ") >= 2:
                continue
            label = str(entry.get("label") or "")
            if _DIFFERENCE_KEY_RE.search(key) or _DIFFERENCE_KEY_RE.search(label):
                continue
            rendered = str(entry.get("rendered") or "")
            occurrences = _printed_value_occurrences(full_text, entries, rendered)
            if occurrences < 2:
                continue
            offset = match.start()
            add(
                ("change", key),
                "a stated change is bound to " + repr(key) + " ("
                + (label or entry["source"]) + "), printed " + repr(rendered)
                + ", which is not a difference; the two compared estimates both "
                "print " + repr(rendered) + " (" + str(occurrences)
                + " printed occurrences), so the stated change is empty",
                where="paper.tex L" + str(_line_of(full_text, offset)),
                snippet=match.group(0),
            )

        # 4. a figure note that gives one n for several facets.
        dif_ns = _dif_facet_ns(results)
        if dif_ns:
            for sidecar in sidecars or ():
                if not isinstance(sidecar, Mapping):
                    continue
                n = sidecar.get("n")
                if isinstance(n, bool) or not isinstance(n, (int, float)) or n <= 0:
                    continue
                encodings = sidecar.get("encodings_v2")
                encodings = encodings if isinstance(encodings, Mapping) else {}
                legacy = sidecar.get("encodings")
                legacy = legacy if isinstance(legacy, Mapping) else {}
                facets = encodings.get("facets") or legacy.get("facets")
                if not isinstance(facets, (list, tuple)) or len(facets) < 2:
                    continue
                if int(n) in dif_ns:
                    continue
                # Phase 1i round-1 FPs (psy_hsls and ho_psy_interest): the note
                # now DISCLOSES the analysed facet n ("the facets analyse
                # separate partitions: Student's sex (n = 18,472), ...") while
                # the sidecar's top-level n stays the analysis-sample n.  A note
                # that prints a recorded facet n is corrected, not a conflict.
                note_ns = {
                    int(value.replace(",", ""))
                    for value in re.findall(
                        _rx("n~s*=~s*([~d,]+)"),
                        str(sidecar.get("note") or sidecar.get("caption") or ""),
                    )
                }
                if note_ns & dif_ns:
                    continue
                display_id = str(
                    sidecar.get("id") or sidecar.get("sidecar") or "figure"
                )
                add(
                    ("figure-n", display_id),
                    "figure " + repr(display_id) + " records n = "
                    + format(int(n), ",") + " for both facets, but the recorded "
                    "analyses use n = "
                    + " and ".join(format(value, ",") for value in sorted(dif_ns)),
                    where=str(sidecar.get("sidecar") or display_id),
                    snippet=str(sidecar.get("note") or sidecar.get("caption") or ""),
                )

        # 5. a distinguishability claim whose recorded difference interval
        #    includes zero.
        including_difference = [
            (label, lower, upper)
            for label, lower, upper in _recorded_difference_intervals(entries)
            if lower <= 0.0 <= upper
        ]
        if including_difference:
            for match in re.finditer(
                _rx(
                    "[^.]{0,160}?~b(?:the two models|the two groups|the "
                    "difference)~b[^.]{0,80}?(?:is|are)~s+statistically~s+"
                    "distinguishable[^.]{0,140}?~."
                ),
                full_text,
                re.IGNORECASE,
            ):
                sentence = match.group(0)
                if "exclude" not in sentence.lower():
                    continue
                label, lower, upper = including_difference[0]
                offset = match.start()
                add(
                    ("distinguishable", label),
                    "a sentence infers that two models are statistically "
                    "distinguishable from an interval that excludes zero, but the "
                    "recorded difference interval " + repr(label) + " ["
                    + str(lower) + ", " + str(upper) + "] includes zero",
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=sentence,
                )

        # 6. a stated widening whose two printed intervals are identical.
        for match in re.finditer(
            _rx("(?:widen(?:ed|s)?|narrow(?:ed|s)?)[^.]{0,80}?~."),
            full_text,
            re.IGNORECASE,
        ):
            context = full_text[max(0, match.start() - 520):match.start()]
            intervals = _interval_values(context, entries)
            if len(intervals) < 2:
                continue
            first, second = intervals[-2], intervals[-1]
            if abs(first[0] - second[0]) > 1e-9 or abs(first[1] - second[1]) > 1e-9:
                continue
            offset = match.start()
            add(
                ("widening", str(first)),
                "the text says the interval widened or narrowed, but the two "
                "printed intervals are identical: [" + str(first[0]) + ", "
                + str(first[1]) + "] and [" + str(second[0]) + ", "
                + str(second[1]) + "]",
                where="paper.tex L" + str(_line_of(full_text, offset)),
                snippet=match.group(0),
            )

        # 7. Batch 64 psychometric claim-number conflicts (unrewritten survivors).
        measurement = (
            results.get("measurement_results")
            if isinstance(results, Mapping)
            and isinstance(results.get("measurement_results"), Mapping)
            else {}
        )
        if measurement:
            from src.analysis_output_contract import _compare_fit_dicts, _configural_fit

            # 7a. Universal 'fits worse ... on every index' refuted by SRMR/fit index.
            p6_num = measurement.get("P6_invariance_numeric_sensitivity")
            p6_ord = measurement.get("P6_invariance")
            cmp_cfg = None
            if isinstance(p6_num, Mapping) and isinstance(p6_ord, Mapping):
                for gv, ng in p6_num.items():
                    og = p6_ord.get(gv)
                    if isinstance(ng, Mapping):
                        if isinstance(ng.get("vs_ordinal_configural"), Mapping):
                            cmp_cfg = dict(ng["vs_ordinal_configural"])
                            break
                        if isinstance(og, Mapping):
                            nf = _configural_fit(ng)
                            of = _configural_fit(og)
                            if nf is not None and of is not None:
                                cmp_cfg = _compare_fit_dicts(nf, of)
                                if cmp_cfg is not None:
                                    break
            if cmp_cfg is None:
                p3_num = measurement.get("P3_cfa_numeric_sensitivity")
                p3_ord = measurement.get("P3_cfa")
                if isinstance(p3_num, Mapping) and isinstance(p3_ord, Mapping):
                    if isinstance(p3_num.get("vs_ordinal"), Mapping):
                        cmp_cfg = dict(p3_num["vs_ordinal"])
                    elif isinstance(p3_num.get("fit"), Mapping) and isinstance(p3_ord.get("fit"), Mapping):
                        cmp_cfg = _compare_fit_dicts(p3_num["fit"], p3_ord["fit"])
            if cmp_cfg is not None and cmp_cfg.get("worse_on_all_indices") is False:
                for m_u in re.finditer(
                    r"\bfits\s+worse\s+than\s+[^.;,\n]{1,70}?\s+on\s+(?:every\s+index|all\s+(?:fit\s+)?indices)\b",
                    full_text,
                    re.IGNORECASE,
                ):
                    add(
                        ("univ-fit", str(m_u.start())),
                        "sentence claims numeric model fits worse on every index, "
                        "but recorded comparison shows better fit on "
                        + ", ".join(cmp_cfg.get("better_indices") or []),
                        where="paper.tex L" + str(_line_of(full_text, m_u.start())),
                        snippet=_sentence_containing(full_text, m_u.start()),
                    )

            # 7b. Pairwise residual correlation bound claimed from SRMR alone.
            p3_cfa = measurement.get("P3_cfa")
            if (
                isinstance(p3_cfa, Mapping)
                and isinstance(p3_cfa.get("residual_cor"), list)
                and len(p3_cfa["residual_cor"]) == 0
                and "empirical_residual_corr_max_abs" not in full_text
            ):
                for m_rc in re.finditer(
                    r"\bresidual\s+correlations\s+(?:did\s+not\s+exceed|were\s+not\s+large\s+enough\s+to\s+(?:fail|exceed))\s+the\s+SRMR\b",
                    full_text,
                    re.IGNORECASE,
                ):
                    add(
                        ("res-srmr", str(m_rc.start())),
                        "sentence claims pairwise residual correlations did not exceed "
                        "the SRMR criterion, but P3_cfa.residual_cor is empty and no "
                        "empirical residual correlation key is cited",
                        where="paper.tex L" + str(_line_of(full_text, m_rc.start())),
                        snippet=_sentence_containing(full_text, m_rc.start()),
                    )

            # 7c. GRM test-information band floor refuted by endpoint grid value.
            grm_b = measurement.get("P4_grm")
            ti_arr = grm_b.get("test_information") if isinstance(grm_b, Mapping) else None
            if isinstance(ti_arr, list) and ti_arr:
                for m_ti in re.finditer(
                    r"\bstayed\s+above\s+\\val\{results\.measurement_results\.P4_grm\.test_information\.(\d+)\}"
                    r"[^.;\n]{0,140}?\bfrom\s+\\val\{results\.measurement_results\.P4_grm\.theta_grid\.(\d+)\}\s+to\s+"
                    r"\\val\{results\.measurement_results\.P4_grm\.theta_grid\.(\d+)\}",
                    full_text,
                ):
                    fi, ai, bi = int(m_ti.group(1)), int(m_ti.group(2)), int(m_ti.group(3))
                    lo_i, hi_i = sorted((ai, bi))
                    if 0 <= fi < len(ti_arr) and 0 <= lo_i <= hi_i < len(ti_arr):
                        actual_min = min(float(ti_arr[j]) for j in range(lo_i, hi_i + 1))
                        if round(actual_min, 2) < round(float(ti_arr[fi]), 2) - 1e-9:
                            add(
                                ("grm-floor", str(m_ti.start())),
                                f"sentence states test information stayed above {float(ti_arr[fi]):.2f}, "
                                f"but the minimum across grid indices {lo_i}..{hi_i} is {actual_min:.2f}",
                                where="paper.tex L" + str(_line_of(full_text, m_ti.start())),
                                snippet=_sentence_containing(full_text, m_ti.start()),
                            )

            # 7d. Numeric invariance ladder attributed to MLR when estimator is ML (M5a),
            #     or invariance rule cutoffs bound directly to observed step deltas (S1).
            masked_rf = re.sub(
                r"\\(?:val|label|ref|[A-Za-z]*cite[A-Za-z]*)\{[^{}]*\}",
                lambda m: "x" * len(m.group(0)),
                full_text,
            )
            masked_rf = re.sub(r"\.(?=\d)", "d", masked_rf)
            if isinstance(p6_num, Mapping) and any(
                isinstance(g, Mapping) and str(g.get("estimator") or "").upper() == "ML"
                for g in p6_num.values()
            ):
                clause_mlr_rf = re.compile(
                    r"(?:\b(?:invariance\s+ladder|ladder)\b[^;:.!?\n]{0,70}?\bunder\s+MLR\b"
                    r"|\b(?:the|a)\s+numeric\s+MLR\s+(?:invariance\s+|sensitivity\s+)?ladder\b)",
                    re.IGNORECASE,
                )
                from src import registry_resolver as _rr_7d

                b66_on = _rr_7d.active() is not None
                with_mlr_rf = re.compile(
                    r"\b(?:invariance\s+|sensitivity\s+)?ladder\b"
                    r"(?:,\s*(?:by\s+contrast|however|for\s+example|in\s+turn|instead|meanwhile)\s*,|[^,;:.!?\n]){0,70}?"
                    r"\bwith\s+MLR\b",
                    re.IGNORECASE,
                )
                numeric_ladder_rf = re.compile(
                    r"\bnumeric\s+(?:MLR\s+)?(?:sensitivity\s+)?(?:invariance\s+)?ladder\b",
                    re.IGNORECASE,
                )
                for m_s in re.finditer(r"[^.!?\n]+[.!?]?", masked_rf):
                    s_orig = full_text[m_s.start():m_s.end()]
                    mlr_spans = list(clause_mlr_rf.finditer(s_orig)) + list(with_mlr_rf.finditer(s_orig))
                    b66_hit = bool(
                        b66_on
                        and any(
                            numeric_ladder_rf.search(
                                re.split(r"[,;:.!?\n]", s_orig[max(0, m_h.start() - 40):m_h.start()])[-1]
                                + m_h.group(0)
                            )
                            for m_h in mlr_spans
                        )
                    )
                    if b66_hit or (
                        "P6_invariance_numeric_sensitivity" in s_orig
                        and clause_mlr_rf.search(s_orig)
                    ):
                        add(
                            ("inv-mlr", str(m_s.start())),
                            "sentence attributes numeric invariance ladder to MLR, "
                            "but P6_invariance_numeric_sensitivity records estimator 'ML'",
                            where="paper.tex L" + str(_line_of(full_text, m_s.start())),
                            snippet=s_orig.strip(),
                        )
            step_delta_rf = (
                r"results\.measurement_results\.P6_invariance[^.{}}]*\.[^.{}}]+\."
                r"(?:steps\.\d+|steps_by_name\.[A-Za-z_]+)\.delta_(?:cfi|rmsea)"
            )
            for m_cp in re.finditer(
                r"\b(?:within|inside)\s+the\s+\\val\{([^{}]+)\}\s+and\s+\\val\{([^{}]+)\}\s+"
                r"bounds\s+of\s+the\s+(?:Chen(?:\s*\(\d{4}\))?\s+|invariance\s+)?rule\b",
                full_text,
                re.IGNORECASE,
            ):
                k1_cp, k2_cp = m_cp.group(1).strip(), m_cp.group(2).strip()
                for bad_k in (k1_cp, k2_cp):
                    if "invariance_rule.thresholds." not in bad_k:
                        add(
                            ("inv-step-rule", f"{m_cp.start()}:{bad_k}"),
                            "invariance decision rule binds "
                            + repr(bad_k)
                            + " instead of invariance_rule.thresholds",
                            where="paper.tex L" + str(_line_of(full_text, m_cp.start())),
                            snippet=_sentence_containing(full_text, m_cp.start()),
                        )
            for rule_rx in (
                re.compile(
                    r"\b(?:within|inside)\s+the\s+\\val\{(" + step_delta_rf + r")\}\s+(?:tolerance|bound|cutoff|threshold)\b",
                    re.IGNORECASE,
                ),
                re.compile(
                    r"(?:if\s+and\s+only\s+if|\bholds\s+(?:if\s+and\s+only\s+if|iff|when)\b)"
                    r"(?:\\val\{[^{}]*\}|\.(?=\d)|[^;.\n]){0,260}?\\val\{(" + step_delta_rf + r")\}",
                    re.IGNORECASE,
                ),
                re.compile(
                    r"(?:\\Delta\s*\}?\s*\$?\s*CFI|change\s+in\s+(?:the\s+)?(?:comparative\s+fit(?:\s+index)?|CFI))\s*\$?\s*"
                    r"(?:\\geq?|<=|\\leq?|>=|=|\bis\s+at\s+least)\s*\$?\s*"
                    r"\\val\{(results\.measurement_results\.P3_cfa[^.{}}]*\.fit_rule\.thresholds\.[^{}]+)\}",
                    re.IGNORECASE,
                ),
            ):
                for m_sd in rule_rx.finditer(full_text):
                    add(
                        ("inv-step-rule", f"{m_sd.start()}:{m_sd.group(1)}"),
                        "invariance decision rule binds "
                        + repr(m_sd.group(1))
                        + " instead of invariance_rule.thresholds",
                        where="paper.tex L" + str(_line_of(full_text, m_sd.start())),
                        snippet=_sentence_containing(full_text, m_sd.start()),
                    )

            # 7e. Superlative response_distribution.<cat> item-ranking or quoted-stem mismatch (B65-3).
            ctt_rf = measurement.get("P1_ctt")
            ctt_items_rf = ctt_rf.get("items") if isinstance(ctt_rf, Mapping) else None
            if isinstance(ctt_items_rf, list) and len(ctt_items_rf) >= 2 and "response_distribution." in full_text:
                rows_rf: list[tuple[int, str, dict[str, float]]] = []
                ok_rf = True
                for idx_i, row_i in enumerate(ctt_items_rf):
                    if not isinstance(row_i, Mapping) or not isinstance(row_i.get("response_distribution"), Mapping):
                        ok_rf = False
                        break
                    dist_i: dict[str, float] = {}
                    for dk, dv in row_i["response_distribution"].items():
                        if isinstance(dv, (int, float)) and not isinstance(dv, bool):
                            dist_i[str(dk)] = float(dv)
                        elif isinstance(dv, Mapping) and isinstance(dv.get("pct"), (int, float)):
                            dist_i[str(dk)] = float(dv["pct"])
                    if not dist_i:
                        ok_rf = False
                        break
                    lbl_i = (
                        str(row_i.get("item_label") or row_i.get("label") or "")
                        .replace("\u2019", "'")
                        .strip()
                        .lower()
                    )
                    rows_rf.append((idx_i, lbl_i, dist_i))
                if ok_rf and len(rows_rf) >= 2:
                    rd_rf_re = re.compile(
                        r"\\val\{results\.measurement_results\.P1_ctt\.items\.(\d+)\.response_distribution\.([A-Za-z0-9_-]+)\}"
                    )
                    ltx_q_rf_re = re.compile(r"``((?:(?!'')[^\n])+?)''")
                    all_rf_lbls = [r[1] for r in rows_rf if r[1]]
                    sup_rf_re = re.compile(
                        r"\b(?:items?|indicators?|statements?)\b[^.!?\n]{0,240}?"
                        r"(?P<verb>\b(?:draw|draws|drew|have|has|had|show|shows|showed|receive|receives|received|"
                        r"carry|carries|carried|account\s+for|accounts\s+for))\s+the\s+"
                        r"(?P<dir>largest|highest|greatest|smallest|lowest)\s+(?:share|percentage|proportion)\b",
                        re.IGNORECASE,
                    )
                    range_rf_re = re.compile(
                        r"\b(?:from|between)\s+\\val\{results\.measurement_results\.P1_ctt\.items\.\d+\.response_distribution\."
                        r"[^.!?\n]{1,140}?\b(?:to|and)\s+\\val\{results\.measurement_results\.P1_ctt\.items\.\d+\.response_distribution\.",
                        re.IGNORECASE,
                    )
                    for m_s in re.finditer(r"[^.!?\n]+[.!?]?", masked_rf):
                        s_orig = full_text[m_s.start() : m_s.end()]
                        rd_ms = list(rd_rf_re.finditer(s_orig))
                        sup_m = sup_rf_re.search(s_orig)
                        if (
                            not rd_ms
                            or sup_m is None
                            or len(rd_ms) not in (1, 2)
                            or range_rf_re.search(s_orig)
                        ):
                            continue
                        cats_s = {m.group(2) for m in rd_ms}
                        if len(cats_s) != 1:
                            continue
                        cat_k = next(iter(cats_s))
                        c_idxs = [int(m.group(1)) for m in rd_ms]
                        if any(ci < 0 or ci >= len(rows_rf) for ci in c_idxs):
                            continue
                        is_hi = sup_m.group("dir").lower() in ("largest", "highest", "greatest")
                        ranked_rf = sorted(
                            rows_rf,
                            key=lambda r: (-r[2].get(cat_k, 0.0) if is_hi else r[2].get(cat_k, 0.0), r[0]),
                        )
                        c_pcts = sorted([rows_rf[ci][2].get(cat_k, 0.0) for ci in c_idxs], reverse=is_hi)
                        target_pcts = [ranked_rf[j][2].get(cat_k, 0.0) for j in range(len(c_idxs))]
                        rank_mismatch = len(set(c_idxs)) != len(c_idxs) or any(
                            abs(cp - tp) >= 0.005 for cp, tp in zip(c_pcts, target_pcts)
                        )
                        raw_quotes_s = [
                            q.replace("\u2019", "'").strip().lower()
                            for q in ltx_q_rf_re.findall(s_orig[: sup_m.start("verb")])
                        ]
                        quotes_s = [
                            q
                            for q in raw_quotes_s
                            if len(q.split()) >= 4 or any(q in al or al in q for al in all_rf_lbls)
                        ]
                        cited_lbls_s = [rows_rf[ci][1] for ci in c_idxs]
                        quote_mismatch = bool(
                            quotes_s
                            and (
                                len(quotes_s) != len(c_idxs)
                                or any(
                                    not cited_lbls_s[j]
                                    or (quotes_s[j] not in cited_lbls_s[j] and cited_lbls_s[j] not in quotes_s[j])
                                    for j in range(len(c_idxs))
                                )
                            )
                        )
                        if rank_mismatch or quote_mismatch:
                            add(
                                ("ctt-cat-sup", str(m_s.start())),
                                "sentence claims "
                                + sup_m.group(0)
                                + f" for category {cat_k!r} on item index(es) {c_idxs} ({c_pcts}), "
                                + f"but ranked extremes are {[ranked_rf[j][0] for j in range(len(c_idxs))]} ({target_pcts})",
                                where="paper.tex L" + str(_line_of(full_text, m_s.start())),
                                snippet=s_orig.strip(),
                            )

            # 7f. Presupposed unidimensionality when P3_cfa.fit_rule.overall_pass is False (B65-4 / S3 / DR-C1).
            fit_rule_rf = p3_cfa.get("fit_rule") if isinstance(p3_cfa, Mapping) else None
            if isinstance(fit_rule_rf, Mapping) and fit_rule_rf.get("overall_pass") is False:
                neg_rf_re = re.compile(
                    r"\b(?:not|never|neither|nor|whether|if|fail\w*|cannot|without|question\w*)\b",
                    re.IGNORECASE,
                )
                prior_rf_re = re.compile(
                    r"\b(?:prior|previous|earlier|literature|elsewhere|other|published)\b",
                    re.IGNORECASE,
                )
                presup_rf_re = re.compile(
                    r"\b(?:(?:The|Our|This)\s+(?:finding|result|conclusion)|establishes|demonstrates|confirms|proves)\s+"
                    r"that\s+the\s+(?:[A-Za-z0-9_-]+\s+){0,4}?scale\s+is\s+unidimensional(?P<loc>\s+in\s+this\s+sample)?\b",
                    re.IGNORECASE,
                )
                for m_u2 in presup_rf_re.finditer(full_text):
                    s_fl = max(
                        full_text.rfind(".", 0, m_u2.start()),
                        full_text.rfind("!", 0, m_u2.start()),
                        full_text.rfind("?", 0, m_u2.start()),
                        full_text.rfind("\n", 0, m_u2.start()),
                    )
                    pre_u2 = full_text[max(s_fl + 1, m_u2.start() - 45) : m_u2.start()]
                    if neg_rf_re.search(pre_u2) or (not m_u2.group("loc") and prior_rf_re.search(pre_u2)):
                        continue
                    add(
                        ("unidim-presup", str(m_u2.start())),
                        "sentence presupposes that the scale is unidimensional, "
                        "but P3_cfa.fit_rule.overall_pass is False",
                        where="paper.tex L" + str(_line_of(full_text, m_u2.start())),
                        snippet=_sentence_containing(full_text, m_u2.start()),
                    )

            # 7g. DIF denominator equating analysed sample with data_report.analytic_n (B65-2 / DR-S2).
            dif_rf = measurement.get("P5_dif")
            if isinstance(dif_rf, Mapping) and "data_report.analytic_n" in full_text:
                dif_ns_rf = {
                    int(round(float(gb["n"])))
                    for gb in dif_rf.values()
                    if isinstance(gb, Mapping)
                    and isinstance(gb.get("n"), (int, float))
                    and not isinstance(gb.get("n"), bool)
                }
                an_ent = entries.get("data_report.analytic_n")
                an_val = an_ent.get("value") if isinstance(an_ent, Mapping) else None
                an_int = int(round(float(an_val))) if isinstance(an_val, (int, float)) else None
                if not (an_int is not None and dif_ns_rf and all(dn == an_int for dn in dif_ns_rf)):
                    for m_dd in re.finditer(
                        r"\bThe\s+DIF\s+results\s+describe\s+this\s+analysed\s+sample,\s+"
                        r"the\s+denominator\s+of\s+\\val\{data_report\.analytic_n\}",
                        full_text,
                    ):
                        add(
                            ("dif-denom-inv", str(m_dd.start())),
                            "sentence equates DIF analysed sample with data_report.analytic_n",
                            where="paper.tex L" + str(_line_of(full_text, m_dd.start())),
                            snippet=_sentence_containing(full_text, m_dd.start()),
                        )
        from src import registry_resolver as _rr_b66c

        if _rr_b66c.active() is not None:
            for marker, message, offset in _b66_conflicts(full_text, results, data_report):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
            for marker, message, offset in _b67_conflicts(full_text, results, data_report):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
            for marker, message, offset in _b69_conflicts(
                full_text, results, data_report, str(output_dir or ""), numbers_tex
            ):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
            for marker, message, offset in _b70_conflicts(
                full_text, results, data_report, str(output_dir or ""), numbers_tex
            ):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
            for marker, message, offset in _b71_conflicts(
                full_text, results, data_report, str(output_dir or ""), numbers_tex, spec=spec
            ):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
            for marker, message, offset in _b72_conflicts(
                full_text, results, data_report, str(output_dir or "")
            ):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
            for marker, message, offset in _b68_conflicts(
                full_text, results, data_report, str(output_dir or "")
            ):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
        if not _is_pre_phase1j_recorded_run(results, str(output_dir or "")):
            for marker, message, offset in _b73_conflicts(
                full_text, results, data_report, str(output_dir or ""), numbers_tex, spec=spec
            ):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
            for marker, message, offset in _b74_conflicts(
                full_text, results, data_report, str(output_dir or ""), numbers_tex, spec=spec
            ):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
            for marker, message, offset in _b75_conflicts(
                full_text, results, data_report, str(output_dir or ""), numbers_tex, spec=spec
            ):
                add(
                    marker,
                    message,
                    where="paper.tex L" + str(_line_of(full_text, offset)),
                    snippet=_sentence_containing(full_text, offset),
                )
    return findings


def _b66_conflicts(full_text: str, results: Any, data_report: Any) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 66 claim-number conflicts (round 119), generated runs only."""
    from src import prose_checks as pc

    out: list[tuple[tuple[str, str], str, int]] = []
    masked = pc.b66_mask(full_text)
    # 7h. B66-2: stated per-item GRM threshold count vs the recorded count.
    k_thr = pc.b66_grm_threshold_count(results)
    if k_thr is not None:
        for m in pc.B66_THRESHOLD_COUNT_RE.finditer(masked):
            if pc.b66_threshold_match_exempt(masked, m, k_thr):
                continue
            stated = pc._B66_NUMBER_WORDS.get(m.group("num").lower())
            if stated is not None and stated != k_thr:
                out.append(
                    (
                        ("grm-thr-count", str(m.start())),
                        f"sentence states {stated} thresholds per item, but every P4_grm.params "
                        f"entry records {k_thr} thresholds (b)",
                        m.start(),
                    )
                )
    # 7i. B66-3: weight attributed to the extract while weight_in_extract is False.
    sd = pc.b66_survey_design("", data_report)
    if sd.get("weight_in_extract") is False:
        for kind, start, _end in pc.b66_weight_claims(full_text):
            out.append(
                (
                    ("weight-in-extract", f"{kind}:{start}"),
                    "sentence attributes the sampling weight to the data extract, but "
                    "data_report.survey_design.weight_in_extract is false",
                    start,
                )
            )
    # 7e-bis. B66-4: descriptor noun not carried by the named extremes' stems.
    for d_start, _d_end, desc in pc.b66_descriptor_issues(full_text, results):
        out.append(
            (
                ("ctt-descriptor", str(d_start)),
                f"category-share sentence calls the named extreme items {desc!r} items, "
                "but not every cited item's wording carries that descriptor",
                d_start,
            )
        )
    # 7k. B66-5 (M2): literal trait value vs theta_grid at the clause's
    # nearest test_information key (advisory; no repair).
    measurement = results.get("measurement_results") if isinstance(results, Mapping) else None
    grm = measurement.get("P4_grm") if isinstance(measurement, Mapping) else None
    grid = grm.get("theta_grid") if isinstance(grm, Mapping) else None
    if isinstance(grid, list) and len(grid) >= 2 and all(
        isinstance(g, (int, float)) and not isinstance(g, bool) for g in grid
    ):
        steps = [abs(float(b) - float(a)) for a, b in zip(grid, grid[1:]) if b != a]
        half_step = (min(steps) / 2.0) if steps else 0.0
        trait_re = re.compile(
            r"\btrait\s+value\s+of\s+(?:about\s+|around\s+|roughly\s+|approximately\s+|near\s+)?"
            r"(?P<v>one|two|three|four|five|six|seven|eight|nine|\d+(?:\.\d+)?|\.\d+)\b",
            re.IGNORECASE,
        )
        key_re = re.compile(
            r"\\val\{results\.measurement_results\.P4_grm\.test_information\.(?P<n>\d+)\}"
        )
        for sm in re.finditer(r"[^.!?\n]+[.!?]?", masked):
            s_start = sm.start()
            s_text = full_text[s_start:sm.end()]
            s_mask = masked[s_start:sm.end()]
            breaks = [0] + [
                b.start() for b in re.finditer(r"[;:]|,\s+(?:and|but|while|whereas)\b", s_mask, re.IGNORECASE)
            ] + [len(s_mask)]
            # The trait literal is searched in the unmasked text (its decimal
            # point would be masked).
            for tm in trait_re.finditer(s_text):
                clause = next(
                    (
                        (breaks[i], breaks[i + 1])
                        for i in range(len(breaks) - 1)
                        if breaks[i] <= tm.start() < breaks[i + 1]
                    ),
                    (0, len(s_mask)),
                )
                keys = [
                    km for km in key_re.finditer(s_text)
                    if clause[0] <= km.start() < clause[1]
                ]
                if not keys:
                    continue
                dists = sorted(
                    (min(abs(km.start() - tm.end()), abs(tm.start() - km.end())), int(km.group("n")))
                    for km in keys
                )
                if len(dists) > 1 and dists[0][0] == dists[1][0]:
                    continue
                n_idx = dists[0][1]
                if not 0 <= n_idx < len(grid):
                    continue
                raw_v = tm.group("v").lower()
                v = float(pc._B66_NUMBER_WORDS[raw_v]) if raw_v in pc._B66_NUMBER_WORDS else float(raw_v)
                theta_n = float(grid[n_idx])
                if abs(abs(v) - abs(theta_n)) >= half_step - 1e-9 and half_step > 0:
                    out.append(
                        (
                            ("grm-trait-value", str(s_start + tm.start())),
                            f"sentence places a test_information.{n_idx} bound at a trait value of "
                            f"{tm.group('v')}, but theta_grid.{n_idx} is {theta_n:g}",
                            s_start + tm.start(),
                        )
                    )
    return out


def _b67_conflicts(
    full_text: str, results: Any, data_report: Any
) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 67 claim-number conflicts (round 120), generated runs only."""
    from src import prose_checks as pc

    out: list[tuple[tuple[str, str], str, int]] = []
    # B67-3 (M3, S4, Must 5): SRMR grouped under incremental indices; RMSEA called residual index.
    for m_sp in pc._B67_SRMR_PAREN_RE.finditer(full_text):
        if "residual" in full_text[max(0, m_sp.start() - 30) : m_sp.start()].lower():
            continue
        if pc._B67_COLON_CONTRAST_RE.search(m_sp.group("par")):
            continue
        out.append(
            (
                ("cfa-srmr-incremental", str(m_sp.start())),
                "sentence groups SRMR under incremental indices without naming residual indices",
                m_sp.start(),
            )
        )
    for m_sc in pc._B67_SRMR_COLON_RE.finditer(full_text):
        if "residual" in full_text[max(0, m_sc.start() - 30) : m_sc.start()].lower():
            continue
        if pc._B67_COLON_CONTRAST_RE.search(m_sc.group("body")):
            continue
        out.append(
            (
                ("cfa-srmr-incremental", str(m_sc.start())),
                "sentence groups SRMR under incremental indices without naming residual indices",
                m_sc.start(),
            )
        )
    for m_rp in pc._B67_RMSEA_RESID_PAREN_RE.finditer(full_text):
        if re.search(r"\bSRMR\b|\.srmr\b", m_rp.group("par"), re.IGNORECASE):
            continue
        if pc.b67_rmsea_resid_pre_negated(full_text, m_rp.start()):
            continue
        out.append(
            (
                ("cfa-rmsea-residual", str(m_rp.start())),
                "sentence calls RMSEA a residual fit index rather than an approximation-error index",
                m_rp.start(),
            )
        )
    for m_ra in pc._B67_RMSEA_RESID_APPOS_RE.finditer(full_text):
        if pc.b67_rmsea_resid_pre_negated(full_text, m_ra.start()):
            continue
        out.append(
            (
                ("cfa-rmsea-residual", str(m_ra.start())),
                "sentence calls RMSEA a residual fit index rather than an approximation-error index",
                m_ra.start(),
            )
        )

    # B67-4 (M5, C2): universal cross-category population claims.
    for u_lo, _u_hi, _u_repl, m_hits, total_m in pc.b67_universal_category_issues(
        full_text, results, output_dir="", data_report=data_report
    ):
        out.append(
            (
                ("ctt-univ-cat-pop", str(u_lo)),
                "sentence claims a response category is extreme across all items, "
                f"but it achieves that extreme on {m_hits} of {total_m} items",
                u_lo,
            )
        )

    # B67-5 (M4): unrecorded step-level TLI claimed on P6_invariance.
    if "P6_invariance" in full_text and "TLI" in full_text:
        masked = pc.b66_mask(full_text)
        tli_neg_before = re.compile(
            r"\b(?:no|not|never|neither|nor|without|omits?|omitted|lacks?|lacking|absent|unrecorded)\b",
            re.IGNORECASE,
        )
        tli_neg_after = re.compile(
            r"^\s*(?:is|was|are|were)?\s*(?:not\s+(?:reported|recorded|printed|shown|computed|available)|"
            r"absent|unrecorded|omitted)\b",
            re.IGNORECASE,
        )
        for sm in re.finditer(r"[^.!?\n]+[.!?]?", masked):
            s_start = sm.start()
            s_raw = full_text[s_start : sm.end()]
            s_mask = masked[s_start : sm.end()]
            step_refs = list(pc._B67_P6_STEP_FIT_RE.finditer(s_raw))
            if not step_refs:
                continue
            if not all(
                pc.b67_step_lacks_tli(results, sr.group("blk"), sr.group("grp"), sr.group("k"), sr.group("sname"))
                for sr in step_refs
            ):
                continue
            for tm in re.finditer(r"\bTLI\b", s_mask):
                after_raw = s_raw[tm.end() :]
                if re.match(r"\s*(?:=|:|of|is|was)?\s*\\val\{[^{}]*P3_cfa[^{}]*\.tli\}", after_raw):
                    continue
                pre_w = s_mask[max(0, tm.start() - 35) : tm.start()]
                post_w = s_mask[tm.end() : min(len(s_mask), tm.end() + 35)]
                if tli_neg_before.search(pre_w) or tli_neg_after.search(post_w):
                    continue
                out.append(
                    (
                        ("inv-unrecorded-tli", str(s_start + tm.start())),
                        "sentence claims a multi-group invariance step TLI, but the recorded step fit omits tli",
                        s_start + tm.start(),
                    )
                )

    # B67-6 (M1): GRM test_information rounding-direction conflict.
    for r_lo, _r_hi, _r_txt, n_idx, disp, dir_s in pc.b67_grm_rounding_issues(full_text, results):
        out.append(
            (
                ("grm-ti-rounding-dir", str(r_lo)),
                f"sentence states test information is {dir_s} {disp:.2f} (test_information.{n_idx}), "
                "which fails against the unrounded value",
                r_lo,
            )
        )
    return out


def _b68_conflicts(
    full_text: str, results: Any, data_report: Any, output_dir: str = ""
) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 68 claim-number conflicts (round 121), generated runs only."""
    from src import prose_checks as pc

    out: list[tuple[tuple[str, str], str, int]] = []
    masked = pc.b66_mask(full_text)

    # B68-1: orphaned RQ / Hypothesis stub paragraph.
    for om in pc.b68_orphan_rq_matches(full_text):
        out.append(
            (
                ("orphaned-rq-stub", str(om.start())),
                "orphaned research-question or hypothesis label stub with no question text",
                om.start(),
            )
        )

    # B68-3a (M4): claiming separate uniform and non-uniform p-values when psy_tab4_dif omits them.
    if "uniform" in full_text.lower() and pc.b68_dif_table_lacks_uniform(full_text, output_dir, results):
        for sm in re.finditer(r"[^.!?\n]+[.!?]?", masked):
            s_start = sm.start()
            s_raw = full_text[s_start : sm.end()]
            um = pc._B68_UNIFORM_CORE_RE.search(s_raw)
            if um is None or pc.b68_uniform_claim_denied(s_raw, um.start(), um.end()):
                continue
            out.append(
                (
                    ("dif-unreported-uniform-p", str(s_start + um.start())),
                    "sentence claims uniform and non-uniform DIF p-values are reported, "
                    "but psy_tab4_dif prints overall p only",
                    s_start + um.start(),
                )
            )

    # B68-3b (M4, C1, Must 3): claiming psy_tab2_fit reports steps of the invariance ladder.
    if (
        "tab:psy_tab2_fit" in full_text
        and "invariance ladder" in full_text.lower()
        and pc.b68_tab2_lacks_invariance(full_text, output_dir, results)
    ):
        for sm in re.finditer(r"[^.!?\n]+[.!?]?", masked):
            s_start = sm.start()
            s_raw = full_text[s_start : sm.end()]
            for c_lo, _c_hi, lm in pc.b68_tab2_ladder_clauses(s_raw):
                out.append(
                    (
                        ("tab2-invariance-ladder-claim", str(s_start + c_lo + lm.start())),
                        "sentence claims psy_tab2_fit reports invariance-ladder steps, "
                        "but psy_tab2_fit contains single-group CFA fit rows only",
                        s_start + c_lo + lm.start(),
                    )
                )

    # B68-4 (M4): promising GRM parameters "for each item" when only across-item bounds are given.
    if "discrimination" in full_text.lower() and pc.b68_grm_lacks_per_item_report(full_text, output_dir, results):
        for gm in pc._B68_GRM_PER_ITEM_RE.finditer(full_text):
            pre_w = full_text[max(0, gm.start() - 30) : gm.start()]
            if re.search(r"\b(?:not|never|no|neither|without|whether|if|unless)\b", pre_w, re.IGNORECASE):
                continue
            out.append(
                (
                    ("grm-per-item-promise", str(gm.start())),
                    "sentence promises per-item GRM discrimination and threshold parameters, "
                    "but no GRM item table or complete per-item parameter set is reported",
                    gm.start(),
                )
            )

    # B68-5 (M3): equating data_report.analytic_n with non-missing grouping variable.
    if "data_report.analytic_n" in full_text and pc.b68_has_dropped_missing_group(results, data_report, output_dir):
        for sm in re.finditer(r"[^.!?\n]+[.!?]?", masked):
            s_start = sm.start()
            s_raw = full_text[s_start : sm.end()]
            if (
                "data_report.analytic_n" not in s_raw
                or "n_analyzed" in s_raw
                or "n_dropped_missing_group" in s_raw
                or "P5_dif" in s_raw
            ):
                continue
            am = pc._B68_ANALYTIC_NONMISSING_RE.search(s_raw)
            if am is None:
                continue
            if re.search(r"\b(?:not|never|no|neither|without|regardless|whether|if|unless)\b", s_raw[max(0, am.start() - 30) : am.start()], re.IGNORECASE):
                continue
            out.append(
                (
                    ("analytic-n-nonmissing-group", str(s_start + am.start())),
                    "sentence states data_report.analytic_n requires a non-missing grouping code, "
                    "but n_dropped_missing_group > 0 rows with missing group codes remain in analytic_n",
                    s_start + am.start(),
                )
            )

    # B68-6 (S3): "largest CFI/RMSEA change" bound to smaller-|delta| step.
    if "P6_invariance" in full_text and "delta_" in full_text:
        for d_lo, _d_hi, _old_m, _new_k, fld, c_abs, m_abs in pc.b68_largest_delta_issues(full_text, results):
            out.append(
                (
                    ("inv-largest-delta-step", str(d_lo)),
                    f"sentence calls {fld} (|{c_abs:.4g}|) the largest step change, "
                    f"but another non-configural step has |{fld}| = {m_abs:.4g}",
                    d_lo,
                )
            )

    # B68-7a (Audit N2, Must 6b): definite numeric CFA "fits poorly on every index" when 0 < n_fail < 4.
    n_fail_num = pc.b68_numeric_cfa_fail_count(results)
    if n_fail_num is not None and 0 < n_fail_num < 4:
        for sm in re.finditer(r"[^.!?\n]+[.!?]?", masked):
            s_start = sm.start()
            s_raw = full_text[s_start : sm.end()]
            for em in pc.b68_numeric_every_idx_matches(s_raw):
                out.append(
                    (
                        ("cfa-numeric-every-index", str(s_start + em.start())),
                        f"sentence states the numeric model fails every index, "
                        f"but {n_fail_num} of 4 indices fail while {4 - n_fail_num} pass",
                        s_start + em.start(),
                    )
                )

    # B68-7b (M5): DIF "order of magnitude below" when threshold / ref_dr2 < 8.
    for o_lo, _o_hi, _o_repl, ratio in pc.b68_dif_oom_issues(full_text, results):
        out.append(
            (
                ("dif-order-of-magnitude", str(o_lo)),
                f"sentence calls DIF effect size an order of magnitude below the threshold, "
                f"but the threshold-to-effect ratio is {ratio:.2f}x (< 10x)",
                o_lo,
            )
        )

    # B68-7c: "shrinks ..., from a range of <numeric> to <numeric>".
    if "P3_cfa_numeric_sensitivity.loadings." in full_text and pc.b68_numeric_loadings_shrunk(results):
        for shm in pc._B68_SHRINK_FROM_RANGE_RE.finditer(full_text):
            out.append(
                (
                    ("cfa-shrink-from-range", str(shm.start())),
                    "sentence writes 'shrinks from' the attenuated numeric loading range "
                    "rather than 'shrinks to' that range",
                    shm.start(),
                )
            )

    # B68-7d (S2): reverse-theta continuum tail wording on anxiety scales.
    if "anxiety" in full_text.lower() and pc._B68_REVERSE_POLARITY_DECL_RE.search(full_text):
        for pm in pc._B68_ANX_HIGH_END_RE.finditer(full_text):
            out.append(
                (
                    ("grm-reverse-theta-polarity", str(pm.start())),
                    "sentence places high/severe anxiety at the 'high end of the continuum' "
                    "despite declaring that higher latent values correspond to lower anxiety",
                    pm.start(),
                )
            )

    return out


def _b69_conflicts(
    full_text: str,
    results: Any,
    data_report: Any,
    output_dir: str = "",
    numbers_tex: str = "",
) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 69 claim-number & prose conflicts (round 122), generated runs only."""
    from src import prose_checks as pc

    out: list[tuple[tuple[str, str], str, int]] = []
    values_map: dict[str, str] = {}
    if numbers_tex:
        for mm in pc._NUMBER_MACRO_RE.finditer(numbers_tex):
            values_map[mm.group("key")] = mm.group("value")
    elif output_dir:
        values_map = pc._numbers_tex_values(output_dir)

    # B69-1 (M2, S3): figure layout/axis audit metadata bound in prose.
    for fm in pc.b69_fig_audit_macro_matches(full_text):
        out.append(
            (
                ("fig-layout-axis-bound-as-stat", str(fm.start())),
                f"sentence binds non-substantive figure layout/axis audit key {fm.group('key')}",
                fm.start(),
            )
        )

    # B69-2a (M8): unrecorded DIF "hit rate ... false positives" claim.
    for h_lo, _h_hi, _h_repl in pc.b69_unrecorded_hit_rate_spans(full_text, results):
        out.append(
            (
                ("dif-unrecorded-hit-rate-claim", str(h_lo)),
                "sentence claims an empirical hit rate / zero false-positive rate not recorded in results.json",
                h_lo,
            )
        )

    clean_rf = pc._b69_strip_comments_same_len(full_text)
    # B69-2b (M6): post-style_pass "<prep> <count> <plural-noun> and one." scar.
    for am in pc._B69_AND_ONE_SCAR_RE.finditer(clean_rf):
        out.append(
            (
                ("style-pass-and-one-scar", str(am.start())),
                "dangling 'and one' contrast-strip scar after plural count phrase",
                am.start(),
            )
        )

    # B69-2c: "The planned measurement models has/is/consists".
    for pmv in pc._B69_PLURAL_MODELS_VERB_RE.finditer(clean_rf):
        out.append(
            (
                ("plural-models-singular-verb", str(pmv.start())),
                "plural 'planned ... models' paired with singular verb",
                pmv.start(),
            )
        )

    # B69-3a (M7): universal CFA loading floor.
    for l_lo, _l_hi, _l_repl, min_v in pc.b69_cfa_loading_floor_issues(full_text, results, values_map):
        out.append(
            (
                ("cfa-universal-loading-floor", str(l_lo)),
                f"universal loading floor claim fails against minimum standardized loading ({min_v:.3f})",
                l_lo,
            )
        )

    # B69-3b (S5): unqualified "comparative indices ... all pass" when fit_robust fails.
    for c_lo, _c_hi, _c_repl in pc.b69_cfa_comparative_pass_issues(full_text, results):
        out.append(
            (
                ("cfa-unqualified-comparative-pass", str(c_lo)),
                "unqualified claim that all comparative indices pass ignores failing robust comparative fit",
                c_lo,
            )
        )

    # B69-3c (S5): RMSEA >= .10 called "marginal" / "borderline".
    for m_lo, _m_hi, _m_repl in pc.b69_cfa_marginal_rmsea_issues(full_text, results):
        out.append(
            (
                ("cfa-rmsea-called-marginal", str(m_lo)),
                "sentence calls RMSEA >= .10 'marginal'/'borderline' rather than poor fit",
                m_lo,
            )
        )

    # B69-4a (S7): GRM cross-item parameter range extremum.
    lacks_per_item = pc.b68_grm_lacks_per_item_report(full_text, output_dir, results)
    for g_lo, _g_hi, _g_repl in pc.b69_grm_param_range_issues(full_text, results, values_map):
        if lacks_per_item:
            sent_g = _sentence_containing(full_text, g_lo)
            if pc._B68_GRM_PER_ITEM_RE.search(sent_g):
                continue
        out.append(
            (
                ("grm-param-range-extremum", str(g_lo)),
                "across-item GRM parameter range omits the true minimum or maximum item parameter",
                g_lo,
            )
        )

    # B69-4b (M4): GRM within-item threshold spacing universality.
    for s_lo, _s_hi, _s_repl in pc.b69_grm_spacing_issues(full_text, results):
        out.append(
            (
                ("grm-threshold-gap-universality", str(s_lo)),
                "unscoped within-item threshold spacing inequality does not hold for every item",
                s_lo,
            )
        )

    # B69-4c (S6): unfulfilled Method GRM convergence promise.
    conv_off = pc.b69_grm_unfulfilled_convergence_offset(full_text, results)
    if conv_off is not None:
        out.append(
            (
                ("grm-convergence-promise-unfulfilled", str(conv_off)),
                "Method promises explicit GRM convergence in Results, but Results omits GRM convergence",
                conv_off,
            )
        )

    # B69-4d (M4): loading-CI "overlap substantially" overclaim.
    for o_lo, _o_hi, _o_repl in pc.b69_ci_overlap_issues(full_text, results):
        out.append(
            (
                ("loadings-ci-overlap-overclaim", str(o_lo)),
                "sentence claims loading confidence intervals overlap substantially when < 50% of item pairs overlap",
                o_lo,
            )
        )

    # B69-5a (M5, S2): DIF min_rest eligibility & sample-size reconciliation.
    for kind_d, d_lo, _d_hi, _d_repl in pc.b69_dif_reconciliation_issues(full_text, results, values_map):
        out.append(
            (
                (kind_d, str(d_lo)),
                f"DIF sample or rest-score eligibility statement conflicts with available_rest_mean ({kind_d})",
                d_lo,
            )
        )

    # B69-5b (C1): fairness "reach different conclusions" when scalar holds & 0 DIF flagged.
    if "conclusions" in clean_rf.lower() and pc.b69_fairness_agree_in_substance(results):
        for fm_c in pc._B69_FAIRNESS_DIFF_CONCL_RE.finditer(clean_rf):
            pre_fc = clean_rf[max(0, fm_c.start() - 25) : fm_c.start()]
            if re.search(r"\b(?:not|never|do\s+not|would|could|might|if|had)\b", pre_fc, re.IGNORECASE):
                continue
            out.append(
                (
                    ("fairness-false-conclusion-divergence", str(fm_c.start())),
                    "sentence says the two fairness analyses reach different conclusions when scalar invariance holds and zero DIF items are flagged",
                    fm_c.start(),
                )
            )

    # B69-5c (M1): reverse-coded "high score on the scale ... frequent anxiety".
    if "score" in clean_rf.lower() and pc.b69_has_reverse_negative_affect_polarity(
        full_text, results, data_report=data_report, output_dir=output_dir
    ):
        for hm in pc.b69_high_score_anx_matches(full_text):
            out.append(
                (
                    ("reverse-coded-high-score-polarity", str(hm.start())),
                    "sentence equates a high score on the unreversed scale with frequent/elevated anxiety",
                    hm.start(),
                )
            )

    return out


def _b70_conflicts(
    full_text: str,
    results: Any,
    data_report: Any,
    output_dir: str = "",
    numbers_tex: str = "",
) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 70 claim-number & prose conflicts (round 123), generated runs only."""
    from src import prose_checks as pc

    out: list[tuple[tuple[str, str], str, int]] = []
    values_map: dict[str, str] = {}
    if numbers_tex:
        for mm in pc._NUMBER_MACRO_RE.finditer(numbers_tex):
            values_map[mm.group("key")] = mm.group("value")
    elif output_dir:
        values_map = pc._numbers_tex_values(output_dir)

    # B70-2a: CTT singular category-share superlative rank/clause conflict.
    for c_lo, _c_hi, _c_repl in pc.b70_ctt_singular_superlative_issues(
        full_text, results, values_map, data_report=data_report, output_dir=output_dir
    ):
        out.append(
            (
                ("ctt-singular-superlative-rank", str(c_lo)),
                "singular category-share superlative is attached to an item that is not the category extremum",
                c_lo,
            )
        )

    # B70-2b: Cross-sentence & strongest/weakest CTT stem-descriptor conflict.
    for d_lo, _d_hi, _d_repl in pc.b70_descriptor_issues(
        full_text, results, data_report=data_report, output_dir=output_dir
    ):
        out.append(
            (
                ("ctt-stem-descriptor", str(d_lo)),
                "two-item superlative endorsement descriptor names a stem word absent from one of the two items",
                d_lo,
            )
        )

    # B70-3a: Numeric vs ordinal CFA extreme-item / full-rank preservation conflict.
    for e_lo, _e_hi, _e_repl in pc.b70_cfa_numeric_extreme_rank_issues(full_text, results):
        out.append(
            (
                ("cfa-numeric-extreme-rank", str(e_lo)),
                "numeric sensitivity CFA does not preserve the claimed ordinal loading extreme/rank order",
                e_lo,
            )
        )

    # B70-3b: GRM central_band_*_min_info strict "above" / "exceeds" conflict.
    for b_lo, _b_hi, _b_repl in pc.b70_grm_band_min_above_issues(full_text, results):
        out.append(
            (
                ("grm-band-min-strict-above", str(b_lo)),
                "test information reaches the central-band minimum on the band ('stays at or above', not strict 'above')",
                b_lo,
            )
        )

    # B70-3c: GRM conditional_se_* continuum-end direction conflict.
    for s_lo, _s_hi, _s_repl in pc.b70_grm_se_tail_issues(full_text, results):
        out.append(
            (
                ("grm-se-continuum-end-inverted", str(s_lo)),
                "conditional standard error endpoint/maximum is placed at the opposite end of the latent continuum/grid",
                s_lo,
            )
        )

    # B70-3d: GRM across-item parameter-range scope conflict.
    for g_lo, _g_hi, _g_repl in pc.b70_grm_across_items_scope_issues(
        full_text, output_dir, results
    ):
        out.append(
            (
                ("grm-across-items-scope", str(g_lo)),
                "prose implies per-item GRM parameters are reported/supplied when only across-item summary ranges appear",
                g_lo,
            )
        )

    # B70-4b: P5_dif.*.items.*.delta_pseudo_r2 range & superlative extremum conflict.
    for r_lo, _r_hi, _r_repl in pc.b70_dif_r2_extremum_issues(full_text, results, values_map):
        out.append(
            (
                ("dif-delta-r2-extremum", str(r_lo)),
                "DIF delta pseudo-R2 range or superlative omits the true minimum or maximum item effect size",
                r_lo,
            )
        )

    # B70-4c: P6_invariance change-statistic sign & direction conflict.
    for i_lo, _i_hi, _i_repl in pc.b70_invariance_change_sign_issues(full_text, results):
        out.append(
            (
                ("invariance-change-sign-or-direction", str(i_lo)),
                "invariance step change statistics are misdescribed as all negative or negative delta_cfi is called fit improvement",
                i_lo,
            )
        )

    return out


def _b71_conflicts(
    full_text: str,
    results: Any,
    data_report: Any,
    output_dir: str = "",
    numbers_tex: str = "",
    spec: Any = None,
) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 71 claim-number & prose conflicts (round 124), generated runs only."""
    from src import prose_checks as pc

    out: list[tuple[tuple[str, str], str, int]] = []
    values_map: dict[str, str] = {}
    if numbers_tex:
        for mm in pc._NUMBER_MACRO_RE.finditer(numbers_tex):
            values_map[mm.group("key")] = mm.group("value")
    elif output_dir:
        values_map = pc._numbers_tex_values(output_dir)

    # B71-1a: single-group P3_cfa fit keys attributed to 'The configural model/CFA'.
    for c_lo, _c_hi, _c_repl in pc.b71_cfa_configural_misattrib_issues(
        full_text, results, values_map, data_report=data_report, output_dir=output_dir
    ):
        out.append(
            (
                ("cfa-single-group-called-configural", str(c_lo)),
                "single-group P3_cfa fit statistics are attributed to the configural invariance model",
                c_lo,
            )
        )

    # B71-1b: 'exact fit fails while approximate fit passes' on RMSEA vs CFI/TLI/SRMR.
    for s_lo, _s_hi, _s_repl in pc.b71_exact_approx_fit_swap_issues(full_text, results):
        out.append(
            (
                ("cfa-exact-approx-fit-swapped", str(s_lo)),
                "sentence swaps exact fit (chi-square) with approximate fit (RMSEA)",
                s_lo,
            )
        )

    # B71-1c: CFA fit-verdict flip count across the four indices.
    for v_lo, _v_hi, _v_repl in pc.b71_cfa_verdict_flip_count_issues(full_text, results):
        out.append(
            (
                ("cfa-estimator-verdict-flip-count", str(v_lo)),
                "stated count of CFA fit-verdict flips between ordinal and numeric estimators disagrees with fit_rule",
                v_lo,
            )
        )

    # B71-2b: missing '$p <$' before P5_dif.*.rule.thresholds.p_*.
    for p_lo, _p_hi, _p_repl in pc.b71_dif_p_threshold_ineq_issues(full_text, results):
        out.append(
            (
                ("dif-p-threshold-missing-inequality", str(p_lo)),
                "DIF test flagging rule omits '<' inequality before p-value threshold",
                p_lo,
            )
        )

    # B71-2c: DIF sample called 'smaller than the invariance sample' while subtracting missing-group drops.
    for b_lo, _b_hi, _b_repl in pc.b71_dif_vs_inv_drop_baseline_issues(
        full_text, results, data_report=data_report, output_dir=output_dir
    ):
        out.append(
            (
                ("dif-vs-invariance-drop-baseline", str(b_lo)),
                "sentence subtracts n_dropped_missing_group from the invariance sample, which already excludes missing-group rows",
                b_lo,
            )
        )

    # B71-2d: P1_ctt.items[*].(item_total_r_n|n_used) range extremum conflict.
    for n_lo, _n_hi, _n_repl in pc.b71_ctt_item_n_range_issues(full_text, results, values_map):
        out.append(
            (
                ("ctt-item-n-range-extremum", str(n_lo)),
                "across-item P1_ctt sample-size range omits the true minimum or maximum item count",
                n_lo,
            )
        )

    # B71-2f: unqualified 'administered ... to <sample>' under substantial missingness / non-administration.
    for a_lo, _a_hi, _a_repl in pc.b71_unqualified_administered_issues(
        full_text, results, data_report=data_report, output_dir=output_dir
    ):
        out.append(
            (
                ("unqualified-items-administered", str(a_lo)),
                "sentence states items were administered to the full sample despite substantial missingness and possible non-administration",
                a_lo,
            )
        )

    # B71-3b: dangling sentence-final '<verb> [that] it/this/that is/was not.'.
    for e_lo, _e_hi, _e_repl in pc.b71_dangling_ellipsis_issues(full_text, results):
        out.append(
            (
                ("dangling-copular-ellipsis", str(e_lo)),
                "dangling sentence-final copular ellipsis ('... is/was not.') lacks a predicate antecedent",
                e_lo,
            )
        )

    # B71-3e: unkeyed percentage echoing research_spec.json pre-exclusion numbers.
    for q_lo, _q_hi, _q_repl in pc.b71_spec_echo_pct_issues(
        full_text, results=results, data_report=data_report, output_dir=output_dir, spec=spec
    ):
        out.append(
            (
                ("spec-echo-unkeyed-percentage", str(q_lo)),
                "prose echoes a pre-analysis percentage from research_spec.json not computed by the run",
                q_lo,
            )
        )

    return out


def _b72_conflicts(
    full_text: str,
    results: Any,
    data_report: Any,
    output_dir: str = "",
) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 72 value-aware conflicts for unseen-dataset psychometric runs (gated on active registry)."""
    from src import prose_checks as pc

    out: list[tuple[tuple[str, str], str, int]] = []
    for cc_lo, _cc_hi, _cc_repl in pc.b72_complete_case_dif_method_issues(
        full_text, results=results, data_report=data_report, output_dir=output_dir
    ):
        out.append(
            (
                ("dif-complete-case-called-available-rest", str(cc_lo)),
                "complete-case DIF analysis described as using available-item rest mean/score or sparse-rest exclusions",
                cc_lo,
            )
        )
    for pol_lo, _pol_hi, _pol_repl in pc.b72_reverse_coded_code_direction_issues(
        full_text, results=results, data_report=data_report, output_dir=output_dir
    ):
        out.append(
            (
                ("reverse-coded-code-direction-inverted", str(pol_lo)),
                "sentence claims higher codes point toward greater positive construct on a Disagree-upward reverse-coded scale",
                pol_lo,
            )
        )
    for mk_lo, _mk_hi, _mk_repl in pc.b72_mixed_keyed_subset_issues(
        full_text, results=results, data_report=data_report, output_dir=output_dir
    ):
        out.append(
            (
                ("mixed-keyed-subset-ordering-conflict", str(mk_lo)),
                "mixed-keyed item subset ordering, convergence, or subscale-reliability claim contradicts recorded item statistics",
                mk_lo,
            )
        )
    for cav_lo, _cav_hi, _cav_repl in pc.b72_unqualified_item_bias_caveat_issues(
        full_text, results=results, data_report=data_report, output_dir=output_dir
    ):
        out.append(
            (
                ("unqualified-item-bias-caveat", str(cav_lo)),
                "standalone practice claim omits misspecified-baseline and sample-design caveats",
                cav_lo,
            )
        )
    return out


def _is_pre_phase1j_recorded_run(results: Any, output_dir: str = "") -> bool:
    """True for recorded Phase 1f-1i run folders (Must-5: keep historical pins green)."""
    if output_dir:
        base = os.path.basename(os.path.abspath(output_dir))
        if base == "output":
            base = os.path.basename(os.path.dirname(os.path.abspath(output_dir)))
        if base.startswith(("p1f_", "p1g_", "p1h_", "p1i_", "run_2026")):
            return True
    if (
        isinstance(results, Mapping)
        and "canonical_keys" not in results
        and "figures_generated" in results
        and "display_status" in results
    ):
        return True
    return False


def _b73_conflicts(
    full_text: str,
    results: Any,
    data_report: Any,
    output_dir: str = "",
    numbers_tex: str = "",
    *,
    spec: Any = None,
) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 73 cross-family claim-number conflicts on Phase 1j runs."""
    from src import prose_checks as pc

    entries = numbers_tex_entries(numbers_tex) if numbers_tex else {}
    values = {k: str(v.get("rendered") or "") for k, v in entries.items() if isinstance(v, Mapping)}
    out: list[tuple[tuple[str, str], str, int]] = []
    for kind, lo, _hi, _repl, msg in pc.b73_smoke_prose_issues(
        full_text,
        results=results,
        data_report=data_report,
        values=values,
        output_dir=output_dir,
        spec=spec,
    ):
        if msg:
            out.append(((kind.replace("_", "-"), str(lo)), msg, lo))
    return out


def _b74_conflicts(
    full_text: str,
    results: Any,
    data_report: Any,
    output_dir: str = "",
    numbers_tex: str = "",
    *,
    spec: Any = None,
) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 74 cross-family claim-number conflicts on Phase 1j runs."""
    from src import prose_checks as pc

    entries = numbers_tex_entries(numbers_tex) if numbers_tex else {}
    values = {k: str(v.get("rendered") or "") for k, v in entries.items() if isinstance(v, Mapping)}
    out: list[tuple[tuple[str, str], str, int]] = []
    for kind, lo, _hi, _repl, msg in pc.b74_smoke_prose_issues(
        full_text,
        results=results,
        data_report=data_report,
        values=values,
        output_dir=output_dir,
        spec=spec,
    ):
        if msg:
            out.append(((kind.replace("_", "-"), str(lo)), msg, lo))
    return out


def _b75_conflicts(
    full_text: str,
    results: Any,
    data_report: Any,
    output_dir: str = "",
    numbers_tex: str = "",
    *,
    spec: Any = None,
) -> list[tuple[tuple[str, str], str, int]]:
    """Batch 75 cross-family claim-number conflicts on Phase 1j runs."""
    from src import prose_checks as pc

    entries = numbers_tex_entries(numbers_tex) if numbers_tex else {}
    values = {k: str(v.get("rendered") or "") for k, v in entries.items() if isinstance(v, Mapping)}
    out: list[tuple[tuple[str, str], str, int]] = []
    for kind, lo, _hi, _repl, msg in pc.b75_smoke_prose_issues(
        full_text,
        results=results,
        data_report=data_report,
        values=values,
        output_dir=output_dir,
        spec=spec,
    ):
        if msg:
            out.append(((kind.replace("_", "-"), str(lo)), msg, lo))
    return out


# ---------------------------------------------------------------------------
# estimator_disagreement (K2): SEs of one estimand that differ by more than 5x
# ---------------------------------------------------------------------------


def estimator_disagreement_findings(results: Any) -> list[dict[str, Any]]:
    """K2: estimators of one estimand whose SEs differ by more than 5x.

    Recorded fixture: x4college round-2 results.json -- the regression
    adjustment ATT has SE .1189 while matching, IPW and AIPW have SEs of
    .0062-.0079 at the same n (13,925).  The paper prints the .119 interval and
    describes four of the five estimators as agreeing.

    The family is the recorded estimates block: one estimand, one n per
    estimator.  Each estimator is compared with the median SE of its peers at
    the same n, so one runaway SE produces one finding, not a pair per peer.
    A factor of five is the owner's line (section 1).
    """
    if not isinstance(results, Mapping):
        return []
    estimates = results.get("estimates")
    if not isinstance(estimates, Mapping) or len(estimates) < 3:
        return []
    rows: list[tuple[str, float, int, int]] = []
    for name, entry in estimates.items():
        if not isinstance(entry, Mapping):
            continue
        se = entry.get("se")
        if isinstance(se, bool) or not isinstance(se, (int, float)) or se <= 0:
            continue
        n_treated = entry.get("n_treated")
        n_control = entry.get("n_control")
        if not isinstance(n_treated, (int, float)) or not isinstance(
            n_control, (int, float)
        ):
            continue
        rows.append(
            (str(name), float(se), int(n_treated), int(n_control))
        )
    if len(rows) < 3:
        return []
    findings: list[dict[str, Any]] = []
    for name, se, n_treated, n_control in rows:
        # The estimand's population is the treated sample; a matching estimator
        # records the matched controls (possibly one per treated) as n_control,
        # so the total n row can differ between estimators of the same
        # estimand.  Compare estimators that analyse the same treated students.
        peers = [
            other
            for other in rows
            if other[0] != name and other[2] == n_treated
        ]
        if len(peers) < 2:
            continue
        peer_ses = sorted(peer[1] for peer in peers)
        median = peer_ses[len(peer_ses) // 2]
        if median <= 0 or se <= 5.0 * median:
            continue
        peers_below = [
            (peer_name, peer_se)
            for peer_name, peer_se, _nt, _nc in peers
            if peer_se * 5.0 < se
        ]
        if not peers_below:
            continue
        ratio = se / median
        findings.append(
            _phase1i_finding(
                "estimator_disagreement",
                name + " has SE " + format(se, ".4g") + " at treated n = "
                + format(n_treated, ",") + ", " + format(ratio, ".1f")
                + "x the median SE of the other estimators on the same treated "
                "sample (" + format(median, ".4g") + "); "
                + ", ".join(
                    peer_name + " SE " + format(peer_se, ".4g")
                    for peer_name, peer_se in peers_below
                )
                + ". One estimand cannot have a peer's SE and this one at once",
                where="results.json estimates." + name,
                snippet=json.dumps(
                    {
                        "se": se,
                        "median_peer_se": median,
                        "n_treated": n_treated,
                        "n_control": n_control,
                        "peers": [peer_name for peer_name, _se in peers_below],
                    }
                ),
            )
        )
    return findings


# ---------------------------------------------------------------------------
# The release-record collector and recomputation
# ---------------------------------------------------------------------------


def _collector_output_dir(output_dir: Any) -> str:
    resolved = os.path.abspath(str(output_dir or ""))
    nested = os.path.join(resolved, "output")
    return nested if os.path.isdir(nested) else resolved


def _figure_sidecars(output_dir: str) -> list[dict[str, Any]]:
    sidecars: list[dict[str, Any]] = []
    for directory in (output_dir, os.path.join(output_dir, "figures")):
        if not os.path.isdir(directory):
            continue
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            continue
        for name in names:
            if not (name.startswith("fig_") and name.endswith(".json")):
                continue
            payload = _read_json(os.path.join(directory, name))
            if isinstance(payload, dict):
                payload.setdefault("sidecar", name)
                sidecars.append(payload)
    return sidecars


def collect_observed_fact_findings(
    *,
    output_dir: Any = "",
    config: Optional[Mapping[str, Any]] = None,
    tex: str = "",
    results: Optional[Mapping[str, Any]] = None,
    spec: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Phase 1i section 1/3: every new observed fact for one recorded cell.

    The finalize page-battery producer interface (keyword arguments only).
    Reads the released artifacts in output_dir; tex/results may be passed by
    the caller (the final battery holds them) and are otherwise read from disk.
    Returns findings in the release-collector shape:
    {code, severity, message, where, snippet, source} -- one producer per fact,
    each code in PHASE1I_OBSERVED_FACTS.
    """
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("released_facts: config must be a mapping")
    resolved = _collector_output_dir(output_dir)
    if not os.path.isdir(resolved):
        raise FileNotFoundError("released_facts: no run output directory at " + resolved)
    if not tex:
        tex = _read_text(os.path.join(resolved, "paper.tex")) or ""
    numbers_tex = _read_text(os.path.join(resolved, "numbers.tex")) or ""
    if not isinstance(results, Mapping):
        results = _read_json(os.path.join(resolved, "results.json"))
    sidecars = _figure_sidecars(resolved)
    findings: list[dict[str, Any]] = []
    try:
        from src.manuscript_checks import raw_identifier_findings

        findings.extend(raw_identifier_findings(tex, [], resolved))
    except Exception:  # noqa: BLE001 - a missing producer is the caller's unknown
        pass
    findings.extend(number_unit_mismatch_findings(tex, numbers_tex))
    findings.extend(key_role_mismatch_findings(tex, numbers_tex))
    data_report = _read_json(os.path.join(resolved, "data_report.json"))
    findings.extend(
        claim_number_conflict_findings(
            tex, numbers_tex, sidecars, results,
            data_report=data_report if isinstance(data_report, Mapping) else None,
            output_dir=resolved,
        )
    )
    findings.extend(estimator_disagreement_findings(results))
    findings.sort(key=lambda item: (str(item.get("code")), str(item.get("where"))))
    return findings


def recompute_observed_facts(
    output_dir: Any,
    config: Optional[Mapping[str, Any]] = None,
    spec: Optional[Mapping[str, Any]] = None,
) -> dict[str, Optional[bool]]:
    """Recompute the Phase 1i observed/pending facts from the released files.

    Returns {fact: bool | None}; None means the producer could not run (an
    unknown, never clean).  This is the release-record recomputation for the
    facts that are recorded but not fail-closed, so it is deliberately NOT
    folded into recompute_fail_closed(): the J20 stored-vs-recomputed
    comparison stays fail-closed-only (Phase 1h round-1 F2).
    """
    resolved = _collector_output_dir(output_dir)
    facts: dict[str, Optional[bool]] = {
        code: None for code in PHASE1I_RELEASE_RECORD_FACTS
    }
    if not os.path.isdir(resolved):
        return facts
    try:
        findings = collect_observed_fact_findings(output_dir=resolved, config=config)
    except Exception:  # noqa: BLE001 - an unavailable producer is an unknown
        findings = []
        for code in PHASE1I_OBSERVED_FACTS:
            facts[code] = None
    else:
        observed = {
            str(item.get("code") or "")
            for item in findings
            if str(item.get("severity")) in ("error", "critical", "major")
        }
        for code in PHASE1I_OBSERVED_FACTS:
            facts[code] = code in observed
    tex = _read_text(os.path.join(resolved, "paper.tex")) or ""
    results = _read_json(os.path.join(resolved, "results.json"))
    try:
        from src import figure_checks
    except Exception:  # noqa: BLE001
        return facts
    try:
        collision = figure_checks.run_figure_checks(
            resolved, spec if isinstance(spec, Mapping) else None
        )
        facts["figure_label_collision"] = any(
            str(item.get("code")) == "figure_label_collision" for item in collision
        )
    except Exception:  # noqa: BLE001 - no PDF / no PyMuPDF: unknown, not clean
        facts["figure_label_collision"] = None
    try:
        encoding = figure_checks.collect_release_figure_findings(
            output_dir=resolved,
            config=config,
            tex=tex,
            results=results,
            spec=spec,
        )
        facts["figure_encoding_conflict"] = any(
            str(item.get("code")) == "figure_encoding_conflict" for item in encoding
        )
    except Exception:  # noqa: BLE001
        facts["figure_encoding_conflict"] = None
    return facts
