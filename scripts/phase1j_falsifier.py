#!/usr/bin/env python
"""Phase 1j N4: the falsifier on the Claude API (decision F, plan 8.5).

An independent falsifier checks each RELEASED paper in a fresh conversation with
claude-sonnet-5-5: one request per paper, no shared history. It sends the final
PDF and the run's records -- the compact results view, the fact sheet and the
data report -- and asks for findings as JSON: severity, page, the quoted text,
the record it contradicts, and why. It never sends the builder's notes, diffs or
this plan. The request names output_config effort "high" (no temperature: the
model rejects a non-default one) and leaves a 16,000-token output cap, because
the model thinks adaptively at that effort and thinking counts against the cap
and bills as output. The answer is read from text blocks only; thinking blocks
are skipped and their tokens stay in the metered usage row.

A paper is falsifier-clean only when the call ended end_turn and has no
error-level finding. The other stop outcomes are falsifier failures, never
findings about the paper and never clean: max_tokens -> truncated, refusal ->
refused with its stop_details (it goes to the owner), anything else ->
unexpected. An unparsed answer is never clean either.

A diagnostic read (the fix trial, 2026-11-10, owner-approved): with --diagnostic
the script also reads a FINISHED paper that was not released (run_status.json
says released: false) and has a paper.pdf. The request is the same as for a
released paper; nothing in it says the paper was blocked. The record is kept
apart, under <output root>/_diagnostic/<cell>/, and carries diagnostic: true and
released: false. It is never a release verdict: clean is false in it whatever
the findings say, and what the read found is in summary.error_free. Its usage
row goes to the same ledger with diagnostic: true, so it counts against the
US$65 cap like any call. Without --diagnostic nothing changes: a paper that
was not released is refused.

This script does not start itself over the batch. The two-paper check on recorded
1i releases is owner-approved (2026-11-07) and costs well under US$1.50; the
default is a dry run that builds and saves every payload without a model call.
Pass --run to spend, which refuses to start a call that could take the recorded
Claude API total past the cap (US$65 by default).

Metering and ledger mirror scripts/phase1i_vision.py: every call is metered from
the response usage at the configured claude-sonnet-5-5 rates and appended to a
JSONL ledger whose path and sha256 are recorded. The round report can read that
ledger by naming it in the round manifest's "claude_api_ledgers" list.

The US$65 stop (part 1, round four 2026-11-07) reads
runs/phase1j_claude_cap_register.json by default: one item per ledger that
counts against the cap. The WP7 LSAR re-anchor is recomputed from its tracked
record (US$5.834748 +- US$0.01), the falsifier's own ledger is summed on every
read, and the WP8 LSAR-scoring item is summed on every read from the review
ledgers scripts/phase1j_lsar.py records for every review attempt it dispatches:
the per-paper score records plus the scorer's attempt_ledgers.jsonl, which keeps
the failed attempts too (round six; US$0 until a review is dispatched).
--claude-ledger
only adds extra ledgers. A ledger path that is not a file, a ledger with no row
the script can price, or a recorded total that no longer recomputes refuses
before anything is sent.

Saves, per paper, under work/phase1j_falsifier/<run>/:
  prompt.txt      the text prompt (the PDF is attached, not pasted; its path,
                  sha256 and size are in request_meta.json)
  request_meta.json
  response.txt    the model's response (text blocks only)
  findings.json   the parsed findings, the clean verdict, any falsifier_failure
                  (truncated / refused / unexpected) and any disagreement
  call.json       the metered usage of this call
Ledger: runs/phase1j_falsifier_usage.jsonl

Usage:
  .venv/bin/python scripts/phase1j_falsifier.py --run-dir output/<cell>     # dry run
  .venv/bin/python scripts/phase1j_falsifier.py --run --run-dir output/<cell> --run-dir output/<cell2>
  .venv/bin/python scripts/phase1j_falsifier.py --run-dir output/<cell> --disagree "<cell>:1:why I disagree"
  (a finding of a diagnostic read: add --diagnostic, and the disagreement goes
  beside the finding in <output root>/_diagnostic/<cell>/findings.json)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = "claude-sonnet-5-5"
PROVIDER = "anthropic"
#: Part 5 (owner-approved 2026-11-07): a usage row billed by the Message
#: Batches API is priced at the configured discount and marked with this value.
BATCH_BILLING = "batch"
#: One answer, thinking included, has to fit. claude-sonnet-5-5 thinks
#: adaptively at effort "high" when no thinking setting is passed; thinking
#: counts against max_tokens and bills as output, so 4,000 could come back cut
#: off or empty (the 1i judges' failure). 16,000 is still a normal
#: non-streaming call.
DEFAULT_MAX_TOKENS = 16000
#: Named explicitly in the request so the saved request/meta records the effort
#: the model ran at (no thinking setting: adaptive thinking at this effort).
OUTPUT_EFFORT = "high"
CAP_USD = 100.0
OUTPUT_ROOT = ROOT / "work" / "phase1j_falsifier"
#: The fix trial (2026-11-10): a diagnostic read's files go under this folder
#: of the output root, one level below where a release verdict is looked up
#: (<output root>/<cell>/findings.json), so no reader of release verdicts can
#: take one for the other.
DIAGNOSTIC_DIR = "_diagnostic"
USAGE_LEDGER = ROOT / "runs" / "phase1j_falsifier_usage.jsonl"
CONFIG = ROOT / "config.yaml"
#: Part 1 (round four 2026-11-07): the Claude counterpart of the DeepSeek cap
#: register. ClaudeApiBudget reads it by default; --claude-ledger only adds
#: extra ledgers. Every item is recomputed, so a missing, unpriceable or stale
#: ledger refuses instead of counting zero.
CLAUDE_CAP_REGISTER = ROOT / "runs" / "phase1j_claude_cap_register.json"

#: Round six (2026-11-08): the 1j LSAR scorer appends one row per dispatched
#: review attempt (succeeded or failed) to this file under its score directory,
#: so the WP8 register item can count every attempt the scorer made.
LSAR_ATTEMPTS_LEDGER = "attempt_ledgers.jsonl"
EDMARS_ROOT = ROOT.parents[1]

#: A finding at one of these severities blocks the clean verdict. Anything the
#: model marks with an unrecognised severity is also treated as error-level
#: (fail closed): the verdict never assumes leniency.
ERROR_LEVEL_SEVERITIES = ("error", "critical")
KNOWN_SEVERITIES = ("error", "critical", "warning", "info", "note")

#: Guards on what is sent: an enormous record or a very large PDF is refused
#: rather than silently truncated (a truncated record could hide a contradiction).
MAX_RECORD_CHARS = 600_000
MAX_PDF_BYTES = 30 * 1024 * 1024

FALSIFIER_CHECKLIST = """\
Checklist -- the Phase 1i page-check criteria, reused where they apply:
1. Required displays: each required table and figure is present, placed in the
   paper, and shown in the PDF; a sidecar file alone is not presence.
2. Tables: not clipped, not empty, and the header is not printed twice.
3. Raw identifiers: no variable code or pipeline identifier appears in prose or
   tables where a reader-facing label belongs.
4. Display sentences: every display sentence, note, title and caption is true
   and complete against the run's records; a note never names a statistic,
   column or series the display does not show.
5. Prose numbers: a printed value's unit does not contradict its record; a role
   word (for example "of the treated") is not bound to the wrong kind of key;
   summary, change and interval claims are not refuted by the printed numbers;
   estimators of one estimand do not report standard errors that disagree by
   more than 5x; no raw NCES or item identifier appears in prose.
6. Figures: no raw code is drawn in a figure; no label collision or encoding
   conflict.
7. In addition, anything else in the paper that its own records contradict is a
   finding, even if it is outside the seven criteria above.
"""
FALSIFIER_PROMPT = """\
You are an independent falsifier for an automated research manuscript. Your job
is to find statements the paper makes that its own records contradict. You are
not a copy-editor: judge the paper against the records supplied below, not
against outside knowledge or your own expectations of what the study should
report.

You get two things:
1. The final paper as a PDF (attached to this message).
2. The run's own records: the compact results view, the fact sheet and the data
   report (below).

""" + FALSIFIER_CHECKLIST + """
Return ONLY one JSON object, no prose and no code fences:
{"findings": [
  {"severity": "error" | "warning" | "info",
   "page": <PDF page number, or null if the quote cannot be placed>,
   "quote": "<the paper's exact words, at most 40 words>",
   "record": "<the record that contradicts it: its key/path and value>",
   "why": "<one sentence stating the contradiction>"}
]}

severity "error" means the paper asserts something the records contradict or
that the records cannot support; "warning" means an ambiguity or a claim the
records cannot fully check; "info" is a note. A paper is falsifier-clean when it
has no error-level finding. If nothing is contradicted, return {"findings": []}.
Never invent a record value: quote the record you used.
"""


class FalsifierError(RuntimeError):
    """The falsifier cannot run without breaking a rule or inventing a number."""


class FalsifierBudgetError(FalsifierError):
    """The next call could take the recorded Claude API total past the cap."""


# ---------------------------------------------------------------------------
# Records and prompt
# ---------------------------------------------------------------------------


def read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_fact_sheet(run_dir: Path, results: dict, data_report: dict) -> dict:
    """The run's fact sheet: its recorded file, or built from the records."""
    recorded = read_json(run_dir / "fact_sheet.json")
    if isinstance(recorded, dict):
        recorded.setdefault("source", "fact_sheet.json (recorded by the run)")
        return recorded
    try:
        from dataclasses import asdict

        from src import fact_sheet as fact_sheet_mod

        facts = [asdict(fact) for fact in fact_sheet_mod.build_fact_sheet(results, data_report)]
        return {
            "schema": "phase1j-fact-sheet/1",
            "n_facts": len(facts),
            "facts": facts,
            "source": (
                "built by scripts/phase1j_falsifier.py from results.json and "
                "data_report.json (the run recorded no fact_sheet.json)"
            ),
        }
    except Exception as exc:  # noqa: BLE001 - recorded, never silent
        return {
            "status": "fact_sheet_unavailable",
            "error": type(exc).__name__ + ": " + str(exc),
            "source": "none",
        }


def _compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


def _fact_sheet_records_text(fact_sheet: Mapping[str, Any]) -> str:
    """The fact sheet as one compact JSON line per fact (Part 5 proposal 1).

    When every fact has the same keys (the run's own fact sheet does: it is a
    list of one dataclass), the keys are written once under "fact_keys" and each
    fact is one compact JSON array of its values in that order -- one line per
    fact, no indentation, valid JSON. No key and no value is lost: reading
    fact_keys and the row with zip() gives every original fact back exactly.
    A mixed-key sheet falls back to one compact JSON object per fact, which is
    bigger but still lossless.
    """
    facts = [fact for fact in (fact_sheet.get("facts") or [])]
    head = {key: value for key, value in fact_sheet.items() if key != "facts"}
    if not facts:
        return _compact_json({**head, "facts": []})
    return _fact_rows_or_objects(head, facts)


def _fact_rows_or_objects(head: dict, facts: list) -> str:
    """One line per fact, keys written once when the sheet has one key set."""
    key_sets = {tuple(fact.keys()) for fact in facts if isinstance(fact, dict)}
    uniform = (
        len(key_sets) == 1
        and all(isinstance(fact, dict) for fact in facts)
        and len(next(iter(key_sets))) > 0
    )
    if uniform:
        keys = list(next(iter(key_sets)))
        head = {**head, "fact_keys": keys}
        rows = [[fact[key] for key in keys] for fact in facts]
        fact_lines = ",\n".join(_compact_json(row) for row in rows)
        head_parts = [
            _compact_json(key) + ":" + _compact_json(value)
            for key, value in head.items()
        ]
        return (
            "{" + ",".join(head_parts + ['"facts":[\n' + fact_lines + "\n]"]) + "}"
        )
    head_parts = [
        _compact_json(key) + ":" + _compact_json(value) for key, value in head.items()
    ]
    fact_lines = ",\n".join(_compact_json(fact) for fact in facts)
    return "{" + ",".join(head_parts + ['"facts":[\n' + fact_lines + "\n]"]) + "}"


def records_json_text(records: Mapping[str, Any]) -> str:
    """The records block for the request: compact JSON, fact sheet one line per fact.

    Part 5 proposal 1 (owner-approved 2026-11-07): the request keeps the PDF and
    the fact sheet becomes one compact line per fact, with the rest of the
    records sent as compact JSON instead of indent-1 JSON. Nothing is dropped;
    the block is valid JSON.
    """
    parts: list[str] = []
    for key, value in records.items():
        if (
            key == "fact_sheet"
            and isinstance(value, Mapping)
            and isinstance(value.get("facts"), list)
        ):
            parts.append(_compact_json(key) + ":" + _fact_sheet_records_text(value))
        else:
            parts.append(_compact_json(key) + ":" + _compact_json(value))
    return "{" + ",".join(parts) + "}"


#: What VERIFYING records when the PDF is the one finalize compiled
#: (src/orchestrator.py: "VERIFYING.finalize" if finalize_compile else "WRITING").
FINALIZE_PDF = "VERIFYING.finalize"


def _stopped_run_marks(status: Mapping) -> str:
    """Why a released: false record is NOT a finished paper, or "".

    Three writers leave a released: false record beside a Writer-stage PDF, so
    that key alone cannot tell a blocked paper from a run that did not finish:

    - the orchestrator's terminal writer (src/orchestrator.py): it writes
      status_written_by: "terminal_writer" and a terminal_state;
    - the per-run guard (src/run_guard.write_stop_status): it writes
      status_written_by: "run_guard", terminal_state: "ABORTED" and a
      run_guard block with stopped: true;
    - VERIFYING itself when finalize raised: its record carries none of those
      marks, but released_pdf.produced_by says "WRITING", because the PDF is
      the Writer's and finalize never repaired it.

    A finished paper is the positive case: VERIFYING's record, with
    released_pdf.produced_by "VERIFYING.finalize". All 25 recorded 1j release
    records say so, and the one guard-stopped run has no released_pdf block.
    build_payload also requires released_pdf.sha256 to be the hash of the
    paper.pdf on disk, so the record is the record of that PDF.
    """
    marks: list[str] = []
    writer = status.get("status_written_by")
    if writer:
        marks.append("status_written_by=" + repr(writer))
    state = status.get("terminal_state")
    if state:
        marks.append("terminal_state=" + repr(state))
    guard = status.get("run_guard")
    if isinstance(guard, Mapping) and guard.get("stopped"):
        marks.append("run_guard.stopped=True")
    pdf_record = status.get("released_pdf")
    produced_by = pdf_record.get("produced_by") if isinstance(pdf_record, Mapping) else None
    if produced_by != FINALIZE_PDF:
        marks.append("released_pdf.produced_by=" + repr(produced_by))
    return ", ".join(marks)


def build_payload(run_dir: Path, diagnostic: bool = False) -> dict:
    """The PDF and the run's records, with the sizes recorded. Changes nothing.

    The fix trial (2026-11-10): with diagnostic=True a FINISHED run that was
    not released (released: false) is read too, and the payload says so under
    "diagnostic". A released paper is never a diagnostic read. A run whose
    record does not say released: false (no record) is refused either way, and
    so is a run that did not finish: the terminal writer, the per-run guard
    and a VERIFYING whose finalize raised also write released: false, beside a
    PDF finalize never repaired. _stopped_run_marks tells their records from a
    finished paper's. The prompt and the records are built the same for both.
    """
    run_dir = Path(run_dir)
    status = read_json(run_dir / "run_status.json") or {}
    if not isinstance(status, dict):
        status = {}
    released = status.get("released")
    diagnostic_read = False
    if released is not True:
        refusal = (
            "run is not a released paper: " + run_dir.name + " released="
            + repr(released) + " (" + str(status.get("reason") or "")[:200] + ")"
        )
        if not diagnostic:
            raise FalsifierError(refusal)
        if released is not False:
            raise FalsifierError(
                refusal + "; a diagnostic read needs a finished run whose"
                " run_status.json says released: false"
            )
        stopped = _stopped_run_marks(status)
        if stopped:
            raise FalsifierError(
                refusal + "; a diagnostic read needs a finished run with the"
                " PDF finalize made, and this record is of a run that stopped"
                " or whose finalize did not make the PDF (" + stopped + ")"
            )
        diagnostic_read = True
    release = status.get("release") if isinstance(status.get("release"), dict) else {}
    blocked_by = [str(code) for code in (release.get("blocked_by") or [])]
    pdf_path = run_dir / "paper.pdf"
    if not pdf_path.is_file():
        raise FalsifierError("no paper.pdf in " + str(run_dir))
    pdf_bytes = pdf_path.read_bytes()
    if not pdf_bytes.startswith(b"%PDF"):
        raise FalsifierError("paper.pdf does not start with %PDF: " + str(pdf_path))
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise FalsifierError(
            "paper.pdf is " + str(len(pdf_bytes)) + " bytes; the refusal threshold is "
            + str(MAX_PDF_BYTES)
        )
    if diagnostic_read:
        # The record must be the record of THIS PDF. VERIFYING writes the hash
        # of the PDF finalize compiled (all 25 recorded 1j release records
        # match their paper.pdf); a folder that was run again in place could
        # hold an earlier record beside a newer Writer-stage PDF.
        pdf_record = status.get("released_pdf")
        recorded = pdf_record.get("sha256") if isinstance(pdf_record, Mapping) else None
        if not recorded or str(recorded) != sha256_file(pdf_path):
            raise FalsifierError(
                "run is not a released paper: " + run_dir.name + "; a diagnostic"
                " read needs the PDF its record names, and released_pdf.sha256 is"
                " not the hash of the paper.pdf on disk"
            )
    results = read_json(run_dir / "results.json")
    if not isinstance(results, dict):
        raise FalsifierError("no readable results.json in " + str(run_dir))
    data_report = read_json(run_dir / "data_report.json")
    if not isinstance(data_report, dict):
        raise FalsifierError("no readable data_report.json in " + str(run_dir))
    from src.results_view import compact_results_view

    records = {
        "compact_results_view": compact_results_view(results),
        "fact_sheet": _load_fact_sheet(run_dir, results, data_report),
        "data_report": data_report,
    }
    records_text = records_json_text(records)
    if len(records_text) > MAX_RECORD_CHARS:
        raise FalsifierError(
            "the records are " + str(len(records_text)) + " characters; the refusal "
            "threshold is " + str(MAX_RECORD_CHARS) + " (a truncated record could hide "
            "a contradiction)"
        )
    prompt = FALSIFIER_PROMPT + "\n=== RECORDS ===\n" + records_text + "\n"
    return {
        "cell": run_dir.name,
        "run_dir": str(run_dir),
        # The fix trial: never part of the prompt or the records that are sent.
        "diagnostic": diagnostic_read,
        "released": released is True,
        "release_blocked_by": blocked_by if diagnostic_read else [],
        "pdf_path": str(pdf_path),
        "pdf_sha256": sha256_file(pdf_path),
        "pdf_bytes": len(pdf_bytes),
        "records": records,
        "records_text": records_text,
        "records_chars": len(records_text),
        "prompt": prompt,
    }


def build_request(payload: dict, model: str = MODEL, max_tokens: int = DEFAULT_MAX_TOKENS) -> dict:
    """One messages.create request: the PDF as a document block plus the prompt.

    No temperature: claude-sonnet-5-5 rejects a non-default temperature with a
    400, so the request omits it and the model's own default applies.
    output_config names effort "high" explicitly, so the saved request and meta
    record it; with no thinking setting the model thinks adaptively at that
    effort, thinking counts against max_tokens and bills as output.
    """
    data = base64.b64encode(Path(payload["pdf_path"]).read_bytes()).decode("ascii")
    return {
        "model": model,
        "max_tokens": int(max_tokens),
        "output_config": {"effort": OUTPUT_EFFORT},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": data,
                        },
                    },
                    {"type": "text", "text": payload["prompt"]},
                ],
            }
        ],
    }


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


def parse_findings(text: str) -> tuple[list[dict], str]:
    """Parse the falsifier JSON. Returns (findings, parse_status).

    An empty, non-JSON or malformed answer yields ([], status). The caller must
    then treat the paper as NOT clean: an unparsed answer is not evidence of
    cleanliness.
    """
    if not isinstance(text, str) or not text.strip():
        return [], "unparsable: empty response"
    candidate = text.strip()
    candidate = candidate.replace("~~~", "")
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end <= start:
        return [], "unparsable: no JSON object in response"
    try:
        payload = json.loads(candidate[start : end + 1])
    except ValueError as exc:
        return [], "unparsable: invalid JSON: " + str(exc)
    raw_findings = payload.get("findings") if isinstance(payload, dict) else None
    if not isinstance(raw_findings, list):
        return [], "unparsable: no findings list"
    findings: list[dict] = []
    for entry in raw_findings:
        if not isinstance(entry, dict):
            findings.append({
                "severity": "error",
                "severity_recognised": False,
                "page": None,
                "quote": "",
                "record": "",
                "why": "non-object finding: " + json.dumps(entry, default=str)[:200],
            })
            continue
        severity = str(entry.get("severity") or "").strip().lower()
        recognised = severity in KNOWN_SEVERITIES
        try:
            page = int(entry.get("page")) if entry.get("page") is not None else None
        except (TypeError, ValueError):
            page = None
        findings.append({
            "severity": severity if recognised else (severity or "error"),
            "severity_recognised": recognised,
            "page": page,
            "quote": str(entry.get("quote") or "").strip()[:400],
            "record": str(entry.get("record") or "").strip()[:400],
            "why": str(entry.get("why") or "").strip()[:600],
        })
    return findings, "parsed"


def is_clean(findings: list[dict]) -> bool:
    """No error-level finding. An unrecognised severity fails closed."""
    for finding in findings:
        severity = str(finding.get("severity") or "").lower()
        if finding.get("severity_recognised") is False:
            return False
        if severity in ERROR_LEVEL_SEVERITIES:
            return False
    return True


def summary(findings: list[dict], parse_status: str = "parsed") -> dict:
    counts: dict[str, int] = {}
    for finding in findings:
        key = str(finding.get("severity") or "unknown")
        counts[key] = counts.get(key, 0) + 1
    clean = parse_status == "parsed" and is_clean(findings)
    return {
        "n_findings": len(findings),
        "by_severity": counts,
        "n_error_level": sum(
            1 for finding in findings
            if str(finding.get("severity") or "").lower() in ERROR_LEVEL_SEVERITIES
            or finding.get("severity_recognised") is False
        ),
        # An unparsed answer is not evidence of cleanliness: fail closed.
        "parse_status": parse_status,
        "clean": clean,
    }


# ---------------------------------------------------------------------------
# Stop reasons: a call that did not end end_turn is a falsifier failure
# ---------------------------------------------------------------------------

#: The only stop reason whose text is a verdict on the paper.
END_TURN = "end_turn"
#: The response was cut off by max_tokens: its text is not a verdict.
TRUNCATED = "truncated"
#: The model declined the request: no verdict, and the refusal goes to the owner.
REFUSED = "refused"
#: Any other stop reason (pause_turn, stop_sequence, None, ...).
UNEXPECTED = "unexpected"


def _response_stop_reason(response: Any) -> str | None:
    reason = getattr(response, "stop_reason", None)
    if reason is None and isinstance(response, dict):
        reason = response.get("stop_reason")
    return str(reason) if reason is not None else None


def _response_stop_details(response: Any) -> dict | None:
    details = getattr(response, "stop_details", None)
    if details is None and isinstance(response, dict):
        details = response.get("stop_details")
    if details is None:
        return None
    if isinstance(details, dict):
        return details
    dump = getattr(details, "model_dump", None)
    if callable(dump):
        try:
            return dict(dump())
        except Exception:  # noqa: BLE001 - recorded as a repr instead
            pass
    return {"repr": str(details)}


def falsifier_failure(stop_reason: str | None, stop_details: dict | None) -> dict | None:
    """The non-clean stop outcomes, recorded as falsifier failures.

    A call that did not end with end_turn has not read the paper: its stop
    reason is never turned into findings about the paper, and the paper is not
    clean. max_tokens means the answer was truncated; a refusal goes to the
    owner with its stop_details; anything else is unexpected.
    """
    if stop_reason == END_TURN:
        return None
    if stop_reason == "max_tokens":
        return {
            "kind": TRUNCATED,
            "stop_reason": stop_reason,
            "stop_details": stop_details,
            "parse_status": TRUNCATED,
            "why": (
                "the answer was cut off at max_tokens; a truncated answer is "
                "not a verdict on the paper"
            ),
        }
    if stop_reason == "refusal":
        return {
            "kind": REFUSED,
            "stop_reason": stop_reason,
            "stop_details": stop_details,
            "parse_status": REFUSED,
            "why": (
                "the model refused the request; there is no verdict on the "
                "paper and the refusal goes to the owner"
            ),
        }
    return {
        "kind": UNEXPECTED,
        "stop_reason": stop_reason,
        "stop_details": stop_details,
        "parse_status": UNEXPECTED,
        "why": (
            "the API ended the call for a reason this script does not read as "
            "a verdict on the paper"
        ),
    }


# ---------------------------------------------------------------------------
# Claude API budget and metering
# ---------------------------------------------------------------------------


def load_pricing(config_path: Path = CONFIG) -> tuple[dict, str]:
    from src import cost as cost_mod

    config = cost_mod.root_config() if Path(config_path) == CONFIG else None
    if config is None:
        import yaml

        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    pricing = cost_mod.load_pricing(config)
    source = str((config.get("pricing") or {}).get("source") or "")
    return pricing, source


def _ledger_rows(path: Path) -> list[dict]:
    """Rows from a JSON/JSONL ledger in the repo's usage-row shape."""
    if not Path(path).is_file():
        return []
    text = Path(path).read_text(encoding="utf-8")
    rows: list[dict] = []
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    if isinstance(payload, list):
        rows = [row for row in payload if isinstance(row, dict)]
    elif isinstance(payload, dict):
        if any(key in payload for key in ("rows", "calls", "ledger")):
            rows = [
                row for row in (payload.get("rows") or payload.get("calls") or payload.get("ledger") or [])
                if isinstance(row, dict)
            ]
        elif payload.get("model") or payload.get("prompt_tokens") is not None:
            rows = [payload]  # a single usage row saved as its own JSON file
        else:
            rows = []
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _row_cost_usd(
    row: dict, pricing: dict, batch_discount: float | None = None
) -> float | None:
    """One usage row in dollars; a batch-billed row at the discounted rate.

    Part 5 (owner-approved 2026-11-07): the Message Batches API bills every token
    at 50% of the list price, so a row recorded by the batch path carries
    billing = batch and is priced at list x the configured discount.

    Stage 4 (Batch 76, 2026-12-10): unwraps nested row["usage"] dicts (for
    per-display vision review rows) and prices Anthropic 5-minute ephemeral
    cache writes at 1.25x the input rate, distinguishing inclusive prompt_tokens
    (when cache_creation_input_tokens is present) from exclusive prompt_tokens
    (when only cache_creation_tokens is present).
    """
    from src import cost as cost_mod

    usage_src: Mapping[str, Any] = row
    if "usage" in row:
        nested = row.get("usage")
        if isinstance(nested, dict):
            if not any(
                key in nested
                for key in ("prompt_tokens", "input_tokens", "completion_tokens", "output_tokens")
            ):
                return None
            usage_src = nested
        elif nested is not None:
            return None

    model = str(row.get("model") or usage_src.get("model") or "")
    if not model or model not in pricing:
        return None
    provider = str(row.get("provider") or usage_src.get("provider") or PROVIDER)
    cached = int(
        usage_src.get("cached_prompt_tokens")
        if usage_src.get("cached_prompt_tokens") is not None
        else (usage_src.get("cache_read_input_tokens") or 0)
    )
    completion = int(
        usage_src.get("completion_tokens")
        if usage_src.get("completion_tokens") is not None
        else (usage_src.get("output_tokens") or 0)
    )
    if usage_src.get("prompt_tokens") is not None:
        prompt = int(usage_src.get("prompt_tokens") or 0)
        if (
            "cache_creation_input_tokens" in usage_src
            and usage_src.get("cache_creation_input_tokens") is not None
        ):
            cache_write = int(usage_src.get("cache_creation_input_tokens") or 0)
            uncached_only = max(prompt - cached - cache_write, 0)
        else:
            cache_write = int(usage_src.get("cache_creation_tokens") or 0)
            uncached_only = max(prompt - cached, 0)
    else:
        uncached_only = max(int(usage_src.get("input_tokens") or 0), 0)
        cache_write = int(
            usage_src.get("cache_creation_input_tokens")
            if usage_src.get("cache_creation_input_tokens") is not None
            else (usage_src.get("cache_creation_tokens") or 0)
        )
        prompt = uncached_only + cached + cache_write

    usage = cost_mod.TokenUsage(
        agent=str(row.get("agent") or usage_src.get("agent") or "falsifier"),
        model=model,
        provider=provider,
        prompt_tokens=prompt,
        completion_tokens=completion,
        cached_prompt_tokens=cached,
        reasoning_tokens=int(usage_src.get("reasoning_tokens") or row.get("reasoning_tokens") or 0),
        stage=str(row.get("stage") or usage_src.get("stage") or "FALSIFIER"),
        timestamp=row.get("timestamp") or usage_src.get("timestamp") or None,
    )
    if cache_write == 0:
        cost = cost_mod.cost_usd(usage, pricing)
    else:
        rates = (pricing or {}).get(model)
        if not rates:
            return None
        if cost_mod.call_period(usage, pricing) in ("peak", "unknown"):
            rates = pricing.peak.rates.get(model, rates)  # type: ignore[union-attr]
        input_rate = float(rates.get("input", 0.0))
        cached_rate = float(rates.get("cached_input", input_rate))
        output_rate = float(rates.get("output", 0.0))
        cost = (
            uncached_only * input_rate
            + cached * cached_rate
            + 1.25 * cache_write * input_rate
            + completion * output_rate
        ) / 1_000_000.0
    if cost is None:
        return None
    billing = row.get("billing") or usage_src.get("billing")
    if billing == BATCH_BILLING:
        if batch_discount is None:
            raise FalsifierError(
                "a batch-billed usage row cannot be priced without "
                "pricing.batch.anthropic.discount_multiplier"
            )
        cost = float(cost) * float(batch_discount)
    return cost


def load_batch_pricing(config_path: Path = CONFIG) -> dict:
    """The configured batch discount and its source (Part 5, from config.yaml)."""
    import yaml

    from src import cost as cost_mod

    if Path(config_path) == CONFIG:
        config = cost_mod.root_config()
    else:
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    batch = ((config.get("pricing") or {}).get("batch") or {}).get("anthropic") or {}
    discount = batch.get("discount_multiplier")
    if (
        isinstance(discount, bool)
        or not isinstance(discount, (int, float))
        or not 0 < float(discount) <= 1
    ):
        raise FalsifierError(
            "config.yaml pricing.batch.anthropic.discount_multiplier is missing "
            "or not in (0, 1]"
        )
    return {
        "provider": "anthropic",
        "discount_multiplier": float(discount),
        "source": str(batch.get("source") or ""),
    }


def lsar_reanchor_rows(path: Path) -> list[dict]:
    """Every review's call rows from an LSAR re-anchor record.

    The record keeps one ledger per launched review under
    anchors[].reviews[].ledger.calls; each call carries provider, model, stage
    and the token counts. The rows are returned in the usage-row shape, so the
    same pricer that prices a falsifier row prices a review call.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FalsifierBudgetError(
            "the LSAR re-anchor record " + str(path) + " cannot be read: " + str(exc)
        ) from exc
    rows: list[dict] = []
    for anchor in payload.get("anchors") or []:
        for review in anchor.get("reviews") or []:
            ledger = review.get("ledger") or {}
            for call in ledger.get("calls") or []:
                if not isinstance(call, dict):
                    continue
                rows.append({
                    "provider": call.get("provider") or PROVIDER,
                    "model": call.get("model") or MODEL,
                    "stage": call.get("stage") or "review",
                    "agent": "lsar_reanchor",
                    "prompt_tokens": int(call.get("prompt_tokens") or 0),
                    "completion_tokens": int(call.get("completion_tokens") or 0),
                    "cached_prompt_tokens": int(call.get("cached_prompt_tokens") or 0),
                })
    return rows


def lsar_scoring_ledgers(score_dir: Path) -> list[Path]:
    """Every LSAR review ledger the 1j scorer recorded, one per attempt.

    Round five (2026-11-08): the 1j scorer writes runs/phase1j_lsar/<cell>.json
    per scored paper, and each record lists its collected reviews' ledgers under
    review_ledgers[].path (the LSAR reviewers' token_usage.json).

    Round six (2026-11-08): those are only the reviews that succeeded. The
    scorer now appends one row per dispatched review attempt -- failed and
    timed-out attempts included -- to LSAR_ATTEMPTS_LEDGER under its score
    directory, so the register's WP8 item counts every attempt the scorer made.
    The two sources are de-duplicated by ledger path (a collected review is in
    both), and each is fail-closed: a score record with no review_ledgers list,
    an attempt row without a path, or a path that is not a file refuses in the
    caller, so the item can never silently count less than the scorer recorded.
    An attempts record with a row that wrote no ledger at all therefore refuses;
    the US$20 scan cannot price that attempt either.
    """
    directory = Path(score_dir)
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise FalsifierBudgetError(
            "the LSAR score path " + str(directory) + " is not a directory"
        )
    ledgers: list[Path] = []
    seen: set[str] = set()

    def add(entry: str) -> None:
        path = _register_ledger_path(entry)
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            ledgers.append(path)

    for record_path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FalsifierBudgetError(
                "the LSAR score record " + str(record_path) + " cannot be read: "
                + str(exc)
            ) from exc
        if not isinstance(payload, dict):
            raise FalsifierBudgetError(
                "the LSAR score record " + str(record_path) + " is not a JSON object"
            )
        entries = payload.get("review_ledgers")
        if not isinstance(entries, list):
            raise FalsifierBudgetError(
                "the LSAR score record " + str(record_path)
                + " has no review_ledgers list; its counted total cannot be proven"
            )
        for entry in entries:
            path = entry.get("path") if isinstance(entry, dict) else entry
            if not isinstance(path, str) or not path:
                raise FalsifierBudgetError(
                    "the LSAR score record " + str(record_path)
                    + " has a review ledger entry without a path"
                )
            add(path)
    attempts_path = directory / LSAR_ATTEMPTS_LEDGER
    if attempts_path.exists():
        try:
            lines = attempts_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise FalsifierBudgetError(
                "the LSAR attempt record " + str(attempts_path) + " cannot be read: "
                + str(exc)
            ) from exc
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise FalsifierBudgetError(
                    "the LSAR attempt record " + str(attempts_path) + " line "
                    + str(line_number) + " cannot be read: " + str(exc)
                ) from exc
            if not isinstance(row, dict):
                raise FalsifierBudgetError(
                    "the LSAR attempt record " + str(attempts_path) + " line "
                    + str(line_number) + " is not a JSON object"
                )
            path = row.get("path")
            if not isinstance(path, str) or not path:
                raise FalsifierBudgetError(
                    "the LSAR attempt record " + str(attempts_path) + " line "
                    + str(line_number) + " has an attempt without a ledger path; "
                    "its counted total cannot be proven"
                )
            add(path)
    return ledgers


def _register_ledger_path(entry: str) -> Path:
    """A register entry's path: repo-relative, edmars-root-relative or absolute."""
    path = Path(str(entry))
    if path.is_absolute():
        return path
    if str(entry).startswith("repos/"):
        return EDMARS_ROOT / path
    return ROOT / path


def _sum_rows(rows: list[dict], source: Path, pricing: dict,
              batch_discount: float | None) -> float:
    """The priced total of usage rows; an unpriceable or empty ledger refuses."""
    total = 0.0
    priced = 0
    for row in rows:
        cost = _row_cost_usd(row, pricing, batch_discount=batch_discount)
        if cost is None:
            raise FalsifierBudgetError(
                "the ledger " + str(source) + " carries a row this script cannot "
                "price (" + repr(row.get("model") or "(no model)")
                + "); the recorded total cannot be proven under the cap"
            )
        total += cost
        priced += 1
    if priced == 0:
        raise FalsifierBudgetError(
            "the ledger " + str(source) + " has no row this script can price; the "
            "recorded total cannot be proven under the cap"
        )
    return total


def load_claude_cap_register(
    path: Path = CLAUDE_CAP_REGISTER,
    *,
    pricing: dict,
    batch_discount: float | None,
) -> dict:
    """Read and recompute runs/phase1j_claude_cap_register.json.

    Part 1 (round four 2026-11-07): one item per ledger that counts against the
    US$65 cap. A recorded item (the WP7 LSAR re-anchor) is recomputed from the
    file it points at and must agree with its recorded total within its
    tolerance; a computed item (the falsifier ledger) is summed from its rows on
    every read; a lsar_scoring item sums the WP8 scorer's attempt ledgers on
    every read (round six counts failed attempts too). A missing item file, an
    unpriceable row or a stale recorded total raises, so the stop can never run
    on a ledger it did not count.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FalsifierBudgetError(
            "the Claude API cap register " + str(path) + " cannot be read: " + str(exc)
        ) from exc
    if payload.get("schema") != "phase1j-claude-cap-register/1":
        raise FalsifierBudgetError(
            "the Claude API cap register " + str(path) + " schema is "
            + repr(payload.get("schema")) + ", not phase1j-claude-cap-register/1"
        )
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        raise FalsifierBudgetError(
            "the Claude API cap register " + str(path) + " lists no items"
        )
    result: dict = {
        "path": str(path),
        "cap_usd": payload.get("cap_usd"),
        "items": [],
        "total_usd": 0.0,
        "ledger_paths": [],
    }
    for item in items:
        if not isinstance(item, dict):
            raise FalsifierBudgetError(
                "the Claude API cap register " + str(path) + " has a non-object item"
            )
        kind = str(item.get("kind") or "")
        label = str(item.get("label") or item.get("id") or kind)
        counted: float
        if kind == "not_started":
            counted = float(item.get("counted_usd") or 0.0)
            if counted != 0.0:
                raise FalsifierBudgetError(
                    "the not-started register item " + label + " must count US$0"
                )
        elif kind == "lsar_scoring":
            # Round five (2026-11-08): WP8's item, summed on every read from the
            # per-paper score records' review ledgers (the scorer's pricing is
            # this register's pricing: both read config.yaml's Claude rates).
            # Round six: the scorer's attempt_ledgers.jsonl adds every dispatched
            # attempt, failed ones included, de-duplicated by ledger path.
            score_dir = _register_ledger_path(str(item.get("path") or ""))
            counted = 0.0
            for ledger in lsar_scoring_ledgers(score_dir):
                if not ledger.is_file():
                    raise FalsifierBudgetError(
                        "the LSAR review ledger " + str(ledger) + " for register "
                        "item " + label + " does not exist or is not a file; "
                        "nothing is sent"
                    )
                counted += _sum_rows(
                    _ledger_rows(ledger), ledger, pricing, batch_discount
                )
                result["ledger_paths"].append(ledger.resolve())
        elif kind == "vision_review":
            ledger = _register_ledger_path(str(item.get("path") or ""))
            if not ledger.exists():
                counted = 0.0
            else:
                if not ledger.is_file():
                    raise FalsifierBudgetError(
                        "the Claude API vision ledger " + str(ledger) + " for register "
                        "item " + label + " is not a file; nothing is sent"
                    )
                try:
                    raw_lines = ledger.read_text(encoding="utf-8").splitlines()
                except OSError as exc:
                    raise FalsifierBudgetError(
                        "the Claude API vision ledger " + str(ledger) + " cannot be read: "
                        + str(exc)
                    ) from exc
                rows: list[dict] = []
                for line_no, line in enumerate(raw_lines, start=1):
                    if not line.strip():
                        continue
                    try:
                        parsed = json.loads(line)
                    except ValueError as exc:
                        raise FalsifierBudgetError(
                            "the Claude API vision ledger " + str(ledger) + " line "
                            + str(line_no) + " is not valid JSON: " + str(exc)
                        ) from exc
                    if not isinstance(parsed, dict):
                        raise FalsifierBudgetError(
                            "the Claude API vision ledger " + str(ledger) + " line "
                            + str(line_no) + " is not a JSON object"
                        )
                    rows.append(parsed)
                counted = _sum_rows(rows, ledger, pricing, batch_discount)
                result["ledger_paths"].append(ledger.resolve())
        elif kind in ("computed_rows", "lsar_reanchor"):
            ledger = _register_ledger_path(str(item.get("path") or ""))
            if not ledger.is_file():
                raise FalsifierBudgetError(
                    "the Claude API ledger " + str(ledger) + " for register item "
                    + label + " does not exist or is not a file; nothing is sent"
                )
            if kind == "computed_rows":
                rows = _ledger_rows(ledger)
            else:
                rows = lsar_reanchor_rows(ledger)
                if not rows:
                    raise FalsifierBudgetError(
                        "the LSAR re-anchor record " + str(ledger) + " for register "
                        "item " + label + " holds no review ledger; its total cannot "
                        "be proven"
                    )
            counted = _sum_rows(rows, ledger, pricing, batch_discount)
            if kind == "lsar_reanchor":
                expected = item.get("recomputed_expected_usd")
                tolerance = float(item.get("tolerance_usd", 0.01))
                if isinstance(expected, bool) or not isinstance(expected, (int, float)):
                    raise FalsifierBudgetError(
                        "the recorded register item " + label + " has no numeric "
                        "recorded total"
                    )
                if abs(counted - float(expected)) > tolerance:
                    raise FalsifierBudgetError(
                        "the recorded Claude API total for " + label + " is US$"
                        + format(counted, ".6f") + ", not the recorded US$"
                        + format(float(expected), ".6f") + " (tolerance US$"
                        + format(tolerance, ".2f") + "); nothing is sent"
                    )
            result["ledger_paths"].append(ledger.resolve())
        else:
            raise FalsifierBudgetError(
                "the Claude API cap register " + str(path) + " has an unknown item "
                "kind " + repr(kind)
            )
        result["items"].append({
            "id": item.get("id"),
            "kind": kind,
            "label": label,
            "counted_usd": round(counted, 6),
        })
        result["total_usd"] += counted
    result["total_usd"] = round(result["total_usd"], 9)
    return result


def worst_case_list_cost(
    prompt_chars: int, pdf_bytes: int, max_tokens: int, pricing: dict
) -> float:
    """A conservative upper bound for one call at LIST price: every input uncached."""
    rates = pricing.get(MODEL) or {}
    input_tokens = float(prompt_chars + pdf_bytes) / 3.0
    return (
        input_tokens * float(rates.get("input", 0.0))
        + float(max_tokens) * float(rates.get("output", 0.0))
    ) / 1_000_000.0


class ClaudeApiBudget:
    """The recorded Claude API total and the US$65 refusal rule."""

    def __init__(
        self,
        ledger_paths: list[Path] | None = None,
        *,
        cap_usd: float = CAP_USD,
        pricing: dict | None = None,
        batch_discount: float | None = None,
        register_path: Path | None = CLAUDE_CAP_REGISTER,
    ) -> None:
        self.pricing, _ = (pricing, "") if pricing is not None else load_pricing()
        self.cap_usd = float(cap_usd)
        if batch_discount is None:
            try:
                batch_discount = float(load_batch_pricing()["discount_multiplier"])
            except FalsifierError:
                batch_discount = None
        self.batch_discount = batch_discount
        # Part 1 (round four 2026-11-07): the register is read by default and the
        # ledgers passed here are added to it. register_path=None is for tests.
        self.register_path = Path(register_path) if register_path is not None else None
        self.register: dict | None = None
        self.ledger_paths = [Path(path) for path in (ledger_paths or [])]
        self.prior_usd, self.unpriced_rows = self._recompute()

    def _recompute(self) -> tuple[float, list[str]]:
        total = 0.0
        unpriced: list[str] = []
        counted_by_register: set[Path] = set()
        if self.register_path is not None:
            self.register = load_claude_cap_register(
                self.register_path,
                pricing=self.pricing,
                batch_discount=self.batch_discount,
            )
            total += float(self.register["total_usd"])
            counted_by_register = {
                Path(path) for path in self.register["ledger_paths"]
            }
        for path in self.ledger_paths:
            resolved = Path(path).resolve()
            if resolved in counted_by_register:
                # The register already counts this ledger on every read (the
                # falsifier's own usage ledger); counting it again would double
                # the prior total.
                continue
            if not Path(path).is_file():
                raise FalsifierBudgetError(
                    "the Claude API ledger " + str(path) + " does not exist or is "
                    "not a file; the recorded total cannot be proven under the cap"
                )
            rows = _ledger_rows(Path(path))
            priced = 0
            for row in rows:
                cost = _row_cost_usd(
                    row, self.pricing, batch_discount=self.batch_discount
                )
                if cost is None:
                    unpriced.append(str(row.get("model") or "(no model)"))
                    continue
                total += cost
                priced += 1
            if priced == 0:
                raise FalsifierBudgetError(
                    "the Claude API ledger " + str(path) + " has no row this script "
                    "can price; the recorded total cannot be proven under the cap"
                )
        return total, unpriced

    def worst_case_call_usd(self, prompt_chars: int, pdf_bytes: int, max_tokens: int) -> float:
        """A conservative upper bound for one call: every input as uncached."""
        rates = self.pricing.get(MODEL) or {}
        input_tokens = float(prompt_chars + pdf_bytes) / 3.0
        return (
            input_tokens * float(rates.get("input", 0.0))
            + float(max_tokens) * float(rates.get("output", 0.0))
        ) / 1_000_000.0

    def check(self, prompt_chars: int, pdf_bytes: int, max_tokens: int) -> float:
        if self.unpriced_rows:
            raise FalsifierBudgetError(
                "the Claude API ledger carries unpriced rows (" + ", ".join(self.unpriced_rows[:4])
                + "); the recorded total cannot be proven under the cap"
            )
        worst = self.worst_case_call_usd(prompt_chars, pdf_bytes, max_tokens)
        if self.prior_usd + worst > self.cap_usd:
            raise FalsifierBudgetError(
                "refusing the next call: recorded Claude API US$" + format(self.prior_usd, ".4f")
                + " + worst-case call US$" + format(worst, ".4f") + " would pass the US$"
                + format(self.cap_usd, ".2f") + " cap"
            )
        return worst

    def check_total(self, worst_cases: list[float]) -> float:
        """Refuse a whole batch whose projected list-price cost would pass the cap.

        Part 5 (owner-approved 2026-11-07): the projection is at LIST price with
        the full output cap, so the stop holds even if the batch discount did not
        apply.
        """
        if self.unpriced_rows:
            raise FalsifierBudgetError(
                "the Claude API ledger carries unpriced rows ("
                + ", ".join(self.unpriced_rows[:4])
                + "); the recorded total cannot be proven under the cap"
            )
        total = float(sum(worst_cases))
        if self.prior_usd + total > self.cap_usd:
            raise FalsifierBudgetError(
                "refusing the batch: recorded Claude API US$"
                + format(self.prior_usd, ".4f")
                + " + worst-case batch US$" + format(total, ".4f")
                + " at list price would pass the US$"
                + format(self.cap_usd, ".2f") + " cap"
            )
        return total

    def record(self, cost_usd: float) -> None:
        self.prior_usd += float(cost_usd)


def _usage_row(response: Any, model: str, cell: str) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")

    def _get(*names: str) -> int:
        for name in names:
            if isinstance(usage, dict):
                value = usage.get(name)
            else:
                value = getattr(usage, name, None) if usage is not None else None
            if isinstance(value, int):
                return value
        return 0
    input_tokens = _get("input_tokens", "prompt_tokens")
    cache_read = _get("cache_read_input_tokens", "cached_prompt_tokens")
    cache_write = _get("cache_creation_input_tokens")
    output_tokens = _get("output_tokens", "completion_tokens")
    # Thinking tokens are a decomposition of output_tokens, which is the
    # inclusive, billing-authoritative total; keep them in their own field.
    details = getattr(usage, "output_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("output_tokens_details")
    thinking_tokens = 0
    if isinstance(details, dict):
        thinking_tokens = int(details.get("thinking_tokens") or 0)
    elif details is not None:
        thinking_tokens = int(getattr(details, "thinking_tokens", 0) or 0)
    return {
        "schema": "phase1j-falsifier-usage/1",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cell": cell,
        "agent": "falsifier",
        "model": model,
        "provider": PROVIDER,
        "stage": "FALSIFIER",
        "prompt_tokens": input_tokens + cache_read,
        "cached_prompt_tokens": cache_read,
        "cache_creation_tokens": cache_write,
        "completion_tokens": output_tokens,
        "reasoning_tokens": thinking_tokens,
        "output_tokens_details": {"thinking_tokens": thinking_tokens},
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _response_text(response: Any) -> str:
    """The answer text. Only text blocks: a thinking block is not the answer."""
    content = getattr(response, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("content")
    text = ""
    for block in content or []:
        block_type = (
            block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
        )
        if block_type != "text":
            continue
        block_text = (
            block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
        )
        if block_text:
            text += str(block_text)
    return text


def price_usage_row(
    row: dict, pricing: dict, batch_discount: float | None = None
) -> float:
    cost = _row_cost_usd(row, pricing, batch_discount=batch_discount)
    if cost is None:
        raise FalsifierError("the falsifier usage row cannot be priced: " + repr(row.get("model")))
    return cost


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def output_dir_for(cell: str, output_root: Path = OUTPUT_ROOT,
                   diagnostic: bool = False) -> Path:
    """Where one paper's files go: a diagnostic read's are kept apart."""
    if diagnostic:
        return Path(output_root) / DIAGNOSTIC_DIR / cell
    return Path(output_root) / cell


def payload_dir(payload: Mapping[str, Any], output_root: Path = OUTPUT_ROOT) -> Path:
    """The folder for this payload's files (the fix trial: by its own mark)."""
    return output_dir_for(
        str(payload["cell"]), output_root, diagnostic=bool(payload.get("diagnostic"))
    )


def diagnostic_marks(payload: Mapping[str, Any]) -> dict:
    """The marks every saved record of a diagnostic read carries (else none)."""
    if not payload.get("diagnostic"):
        return {}
    return {
        "diagnostic": True,
        "released": False,
        "release_blocked_by": list(payload.get("release_blocked_by") or []),
    }


def mark_diagnostic_findings(findings_payload: dict, payload: Mapping[str, Any]) -> dict:
    """A findings record for a diagnostic read: never a release verdict.

    The paper was not released, so its record must not be readable as
    falsifier-clean by anything that reads "clean": clean is false at the top
    and in the summary whatever the findings say, the verdict basis says
    diagnostic, and what the read itself found is kept under
    summary.error_free (no error-level finding in a read that ended normally).
    A released paper's record is returned unchanged.
    """
    if not payload.get("diagnostic"):
        return findings_payload
    marked = dict(findings_payload)
    block = dict(marked.get("summary") or {})
    block["error_free"] = bool(block.get("clean"))
    block["clean"] = False
    marked["summary"] = block
    marked["clean"] = False
    marked["diagnostic_basis"] = marked.get("verdict_basis")
    marked["verdict_basis"] = "diagnostic"
    marked.update(diagnostic_marks(payload))
    marked["note"] = (
        "a diagnostic read of a paper that was NOT released: its findings are"
        " evidence about the paper and never a release verdict; clean is false"
        " here whatever the findings say, and summary.error_free says whether"
        " the read found an error-level finding. " + str(marked.get("note") or "")
    ).strip()
    return marked


def save_dry_run(payload: dict, request: dict, output_root: Path = OUTPUT_ROOT) -> dict:
    directory = payload_dir(payload, output_root)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "prompt.txt").write_text(payload["prompt"], encoding="utf-8")
    meta = {
        "schema": "phase1j-falsifier-request/1",
        "dry_run": True,
        **diagnostic_marks(payload),
        "cell": payload["cell"],
        "run_dir": payload["run_dir"],
        "pdf_path": payload["pdf_path"],
        "pdf_sha256": payload["pdf_sha256"],
        "pdf_bytes": payload["pdf_bytes"],
        "records_chars": payload["records_chars"],
        "model": request["model"],
        "max_tokens": request["max_tokens"],
        "output_config": request.get("output_config"),
        "request_has_temperature": "temperature" in request,
        "n_content_blocks": len(request["messages"][0]["content"]),
        "prompt_chars": len(payload["prompt"]),
    }
    (directory / "request_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def run_paper(
    run_dir: Path,
    *,
    client: Any,
    model: str = MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    output_root: Path = OUTPUT_ROOT,
    usage_ledger: Path = USAGE_LEDGER,
    cap_usd: float = CAP_USD,
    pricing: dict | None = None,
    ledger_paths: list[Path] | None = None,
    register_path: Path | None = CLAUDE_CAP_REGISTER,
    dry_run: bool = True,
    diagnostic: bool = False,
) -> dict:
    """One fresh call for one released paper; writes its files and ledger row.

    The fix trial (2026-11-10): with diagnostic=True a finished paper that was
    not released is read too; its files go to the diagnostic folder and its
    record is marked (see mark_diagnostic_findings).
    """
    payload = build_payload(Path(run_dir), diagnostic=diagnostic)
    request = build_request(payload, model=model, max_tokens=max_tokens)
    directory = payload_dir(payload, output_root)
    marks = diagnostic_marks(payload)
    if dry_run:
        meta = save_dry_run(payload, request, output_root)
        meta["would_call"] = True
        return meta
    if client is None:
        raise FalsifierError("no API client: pass --run and set ANTHROPIC_API_KEY")
    ledgers = list(ledger_paths or [])
    if Path(usage_ledger).is_file() and Path(usage_ledger) not in ledgers:
        # The output ledger is not required to exist before the first call; the
        # register already counts it when it does (and dedupes it below).
        ledgers.append(Path(usage_ledger))
    budget = ClaudeApiBudget(
        ledgers, cap_usd=cap_usd, pricing=pricing, register_path=register_path
    )
    worst = budget.check(len(payload["prompt"]), payload["pdf_bytes"], max_tokens)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "prompt.txt").write_text(payload["prompt"], encoding="utf-8")
    started = datetime.now(UTC)
    response = client.messages.create(**request)
    row = _usage_row(response, model, payload["cell"])
    if marks:
        # A diagnostic read's row is in the same ledger: it counts against the cap.
        row["diagnostic"] = True
    cost = price_usage_row(row, budget.pricing)
    budget.record(cost)
    row["cost_usd"] = round(cost, 9)
    text = _response_text(response)
    stop_reason = _response_stop_reason(response)
    stop_details = _response_stop_details(response)
    failure = falsifier_failure(stop_reason, stop_details)
    if failure is None:
        findings, parse_status = parse_findings(text)
    else:
        # Never a finding about the paper: the call did not produce a verdict.
        findings, parse_status = [], str(failure["parse_status"])
    verdict = summary(findings, parse_status)
    call = {
        "schema": "phase1j-falsifier-call/1",
        "cell": payload["cell"],
        **marks,
        "model": model,
        "provider": PROVIDER,
        "dry_run": False,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pdf_path": payload["pdf_path"],
        "pdf_sha256": payload["pdf_sha256"],
        "pdf_bytes": payload["pdf_bytes"],
        "records_chars": payload["records_chars"],
        "max_tokens": max_tokens,
        "output_effort": OUTPUT_EFFORT,
        "temperature_sent": False,
        "stop_reason": stop_reason,
        "stop_details": stop_details,
        "falsifier_failure": failure,
        "worst_case_usd_before_call": round(worst, 6),
        "cost_usd": round(cost, 6),
        "claude_api_total_before_usd": round(budget.prior_usd - cost, 6),
        "claude_api_total_after_usd": round(budget.prior_usd, 6),
        "parse_status": parse_status,
        "token_usage": row,
    }
    (directory / "response.txt").write_text(text, encoding="utf-8")
    (directory / "call.json").write_text(json.dumps(call, indent=1) + "\n", encoding="utf-8")
    findings_payload = {
        "schema": "phase1j-falsifier-findings/1",
        "cell": payload["cell"],
        "model": model,
        "parse_status": parse_status,
        "clean": verdict["clean"],
        "stop_reason": stop_reason,
        "falsifier_failure": failure,
        "verdict_basis": "falsifier_failure" if failure else "findings",
        "summary": verdict,
        "findings": findings,
        "note": (
            "findings are kept exactly as the model returned them; DSH disagreements "
            "are added beside a finding under the disagreement key and never edit or "
            "drop it"
        ),
    }
    findings_payload = mark_diagnostic_findings(findings_payload, payload)
    (directory / "findings.json").write_text(
        json.dumps(findings_payload, indent=1) + "\n", encoding="utf-8"
    )
    Path(usage_ledger).parent.mkdir(parents=True, exist_ok=True)
    with Path(usage_ledger).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, default=str) + "\n")
    return {
        "cell": payload["cell"],
        "dry_run": False,
        **marks,
        **({"error_free": bool(verdict["clean"])} if marks else {}),
        "parse_status": parse_status,
        "clean": findings_payload["clean"],
        "n_findings": len(findings),
        "stop_reason": stop_reason,
        "falsifier_failure": failure,
        "cost_usd": round(cost, 6),
        "claude_api_total_after_usd": round(budget.prior_usd, 6),
        "output_dir": str(directory),
    }


# ---------------------------------------------------------------------------
# Part 5 (owner-approved 2026-11-07): one Message Batch for all the calls
# ---------------------------------------------------------------------------


def build_batch_requests(
    payloads: list[dict], model: str = MODEL, max_tokens: int = DEFAULT_MAX_TOKENS
) -> list[dict]:
    """One batch request per paper: the same Messages API request as a single call."""
    return [
        {
            "custom_id": str(payload["cell"]),
            "params": build_request(payload, model=model, max_tokens=max_tokens),
        }
        for payload in payloads
    ]


def project_batch_check(
    payloads: list[dict],
    *,
    client: Any = None,
    model: str = MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    pricing: dict | None = None,
) -> dict:
    """The check projection at LIST price with the whole output cap counted.

    Input tokens are Anthropic's own free count_tokens when a client is
    available, else the conservative chars/3 bound. The output is counted at the
    full max_tokens cap, so the projection covers the worst case; the US$65
    pre-send stop and the check cap are both compared against it.
    """
    prices = pricing if pricing is not None else load_pricing()[0]
    rates = prices.get(model) or {}
    papers = []
    for payload in payloads:
        request = build_request(payload, model=model, max_tokens=max_tokens)
        counted = None
        source = "chars/3 bound (no client)"
        if client is not None:
            try:
                counted = int(
                    client.messages.count_tokens(
                        model=model, messages=request["messages"]
                    ).input_tokens
                )
                source = "count_tokens"
            except Exception as exc:  # noqa: BLE001 - a free count must not stop the check
                counted = None
                source = "chars/3 bound (count_tokens failed: " + type(exc).__name__ + ")"
        if counted is None:
            counted = int((len(payload["prompt"]) + payload["pdf_bytes"]) / 3.0)
        list_cost = (
            float(counted) * float(rates.get("input", 0.0))
            + float(max_tokens) * float(rates.get("output", 0.0))
        ) / 1_000_000.0
        papers.append({
            "cell": payload["cell"],
            "input_tokens": int(counted),
            "input_source": source,
            "output_cap_tokens": int(max_tokens),
            "list_cost_usd": round(list_cost, 6),
            "prompt_chars": len(payload["prompt"]),
            "pdf_bytes": int(payload["pdf_bytes"]),
        })
    total = round(sum(paper["list_cost_usd"] for paper in papers), 6)
    return {
        "papers": papers,
        "n_requests": len(papers),
        "projected_list_cost_usd": total,
        "output_cap_tokens": int(max_tokens),
        "model": model,
        "source": (
            "list prices from config.yaml pricing.per_million_tokens; input tokens"
            " are Anthropic count_tokens when available, else the chars/3 bound;"
            " output counted at the full max_tokens cap"
        ),
    }


def _batch_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _batch_result_type(result: Any) -> str:
    value = _batch_attr(_batch_attr(result, "result"), "type")
    return str(value or "unknown")


def _batch_message(result: Any) -> Any:
    return _batch_attr(_batch_attr(result, "result"), "message")


def run_batch_papers(
    run_dirs: list[Path],
    *,
    client: Any,
    model: str = MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    output_root: Path = OUTPUT_ROOT,
    usage_ledger: Path = USAGE_LEDGER,
    cap_usd: float = CAP_USD,
    pricing: dict | None = None,
    ledger_paths: list[Path] | None = None,
    register_path: Path | None = CLAUDE_CAP_REGISTER,
    batch_pricing: dict | None = None,
    poll_seconds: float = 15.0,
    max_wait_seconds: float = 86400.0,
    check_cap_usd: float | None = None,
    dry_run: bool = True,
    clock: Any = None,
    sleep: Any = None,
    diagnostic: bool = False,
) -> dict:
    """Send every paper's call in ONE Message Batch, then poll until it ends.

    The pre-send stop projects the whole batch at LIST price with every output
    capped at max_tokens, so it holds even if the batch discount did not apply.
    The ledger prices the rows the batch produced at the configured discount
    (pricing.batch.anthropic). A request that errored, expired or was canceled
    means the falsifier did not run and is not clean.

    The fix trial (2026-11-10): with diagnostic=True the batch may also hold
    finished papers that were not released. Each such paper's files go to the
    diagnostic folder and its record is marked; the projection, the check cap
    and the US$65 stop count its request like any other.
    """
    sleep_func = sleep or time.sleep
    now_func = clock or (lambda: datetime.now(UTC))
    prices = pricing if pricing is not None else load_pricing()[0]
    batch_cfg = batch_pricing if batch_pricing is not None else load_batch_pricing()
    discount = float(batch_cfg["discount_multiplier"])
    payloads = [
        build_payload(Path(run_dir), diagnostic=diagnostic) for run_dir in run_dirs
    ]
    diagnostic_cells = [
        str(payload["cell"]) for payload in payloads if payload.get("diagnostic")
    ]
    projection = project_batch_check(
        payloads, client=client, model=model, max_tokens=max_tokens, pricing=prices
    )
    if check_cap_usd is not None and projection["projected_list_cost_usd"] > float(check_cap_usd):
        raise FalsifierBudgetError(
            "refusing the check: its projection at list price with the full output"
            " cap is US$" + format(projection["projected_list_cost_usd"], ".6f")
            + ", over the US$" + format(float(check_cap_usd), ".2f") + " check cap"
        )
    batch_requests = build_batch_requests(payloads, model=model, max_tokens=max_tokens)
    if dry_run:
        cells = []
        for payload in payloads:
            directory = payload_dir(payload, output_root)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "prompt.txt").write_text(payload["prompt"], encoding="utf-8")
            request = build_request(payload, model=model, max_tokens=max_tokens)
            meta = {
                "schema": "phase1j-falsifier-batch-request/1",
                "dry_run": True,
                **diagnostic_marks(payload),
                "cell": payload["cell"],
                "run_dir": payload["run_dir"],
                "pdf_path": payload["pdf_path"],
                "pdf_sha256": payload["pdf_sha256"],
                "pdf_bytes": payload["pdf_bytes"],
                "records_chars": payload["records_chars"],
                "model": model,
                "max_tokens": int(max_tokens),
                "output_config": {"effort": OUTPUT_EFFORT},
                "request_has_temperature": "temperature" in request,
                "n_content_blocks": len(request["messages"][0]["content"]),
                "prompt_chars": len(payload["prompt"]),
            }
            (directory / "batch_request_meta.json").write_text(
                json.dumps(meta, indent=1) + "\n", encoding="utf-8"
            )
            cells.append(meta)
        projection_path = Path(output_root).parent / "phase1j_falsifier_batch_projection.json"
        projection_path.write_text(json.dumps({
            "schema": "phase1j-falsifier-batch-projection/1",
            "generated": now_func().isoformat(timespec="seconds"),
            "dry_run": True,
            "model": model,
            "max_tokens": int(max_tokens),
            "batch": batch_cfg,
            "projection": projection,
            "diagnostic_cells": diagnostic_cells,
            "cells": cells,
        }, indent=1) + "\n", encoding="utf-8")
        return {
            "dry_run": True,
            "n_requests": len(batch_requests),
            "diagnostic_cells": diagnostic_cells,
            "papers": projection["papers"],
            "projected_list_cost_usd": projection["projected_list_cost_usd"],
            "check_cap_usd": check_cap_usd,
            "batch_discount": discount,
            "batch_discount_source": batch_cfg.get("source"),
            "projection_path": str(projection_path),
            "cells": [payload["cell"] for payload in payloads],
        }
    if client is None:
        raise FalsifierError("no API client: pass --run and set ANTHROPIC_API_KEY")
    ledgers = list(ledger_paths or [])
    if Path(usage_ledger).is_file() and Path(usage_ledger) not in ledgers:
        ledgers.append(Path(usage_ledger))
    budget = ClaudeApiBudget(
        ledgers,
        cap_usd=cap_usd,
        pricing=prices,
        batch_discount=discount,
        register_path=register_path,
    )
    worst_total = budget.check_total(
        [paper["list_cost_usd"] for paper in projection["papers"]]
    )
    started = now_func()
    created = client.messages.batches.create(requests=batch_requests)
    batch_id = str(_batch_attr(created, "id") or "")
    if not batch_id:
        raise FalsifierError("the Message Batch was created without an id")
    batch_dir = Path(output_root) / "_batch" / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": "phase1j-falsifier-batch/1",
        "batch_id": batch_id,
        "model": model,
        "max_tokens": int(max_tokens),
        "created_at": started.isoformat(timespec="seconds"),
        "n_requests": len(batch_requests),
        "custom_ids": [request["custom_id"] for request in batch_requests],
        "diagnostic_cells": diagnostic_cells,
        "projected_list_cost_usd": projection["projected_list_cost_usd"],
        "worst_case_list_total_usd": round(worst_total, 6),
        "claude_api_total_before_usd": round(budget.prior_usd, 6),
        "claude_api_cap_usd": float(cap_usd),
        "batch_discount": discount,
        "batch_discount_source": batch_cfg.get("source"),
        "polls": [],
    }
    meta_path = batch_dir / "batch_meta.json"
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    polls = meta["polls"]
    batch = created
    while True:
        status = str(_batch_attr(batch, "processing_status") or "")
        polls.append({"at": now_func().isoformat(timespec="seconds"), "status": status})
        meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        if status == "ended":
            break
        if (now_func() - started).total_seconds() > float(max_wait_seconds):
            raise FalsifierError(
                "the Message Batch did not end within "
                + format(float(max_wait_seconds), ".0f") + " s; its id is " + batch_id
            )
        sleep_func(float(poll_seconds))
        batch = client.messages.batches.retrieve(batch_id)
    by_id = {payload["cell"]: payload for payload in payloads}
    results: list[dict] = []
    total_cost = 0.0

    def write_failure(payload: dict, kind: str, detail: str) -> None:
        directory = payload_dir(payload, output_root)
        directory.mkdir(parents=True, exist_ok=True)
        failure = {
            "kind": "batch_" + kind,
            "why": (
                "the Message Batch request " + kind + " (" + detail + ") before it"
                " returned an answer, so the falsifier did not run on this paper;"
                " this is not clean"
            ),
        }
        (directory / "response.txt").write_text("", encoding="utf-8")
        (directory / "findings.json").write_text(json.dumps(mark_diagnostic_findings({
            "schema": "phase1j-falsifier-findings/1",
            "cell": payload["cell"],
            "model": model,
            "billing": BATCH_BILLING,
            "batch_id": batch_id,
            "parse_status": "batch_" + kind,
            "clean": False,
            "stop_reason": None,
            "falsifier_failure": failure,
            "verdict_basis": "falsifier_failure",
            "summary": {"clean": False, "n_findings": 0},
            "findings": [],
        }, payload), indent=1) + "\n", encoding="utf-8")
        results.append({
            "cell": payload["cell"],
            **diagnostic_marks(payload),
            **({"error_free": False} if payload.get("diagnostic") else {}),
            "billing": BATCH_BILLING,
            "clean": False,
            "n_findings": 0,
            "parse_status": "batch_" + kind,
            "falsifier_failure": failure,
            "cost_usd": 0.0,
        })

    for result in client.messages.batches.results(batch_id):
        cell = str(_batch_attr(result, "custom_id") or "")
        payload = by_id.pop(cell, None)
        if payload is None:
            continue
        kind = _batch_result_type(result)
        if kind != "succeeded":
            write_failure(payload, kind, "no answer")
            continue
        message = _batch_message(result)
        marks = diagnostic_marks(payload)
        row = _usage_row(message, model, cell)
        row["billing"] = BATCH_BILLING
        row["batch_id"] = batch_id
        row["batch_discount"] = discount
        if marks:
            # A diagnostic read's row is in the same ledger: it counts against the cap.
            row["diagnostic"] = True
        cost = price_usage_row(row, prices, batch_discount=discount)
        budget.record(cost)
        total_cost += cost
        row["cost_usd"] = round(cost, 9)
        text = _response_text(message)
        stop_reason = _response_stop_reason(message)
        stop_details = _response_stop_details(message)
        failure = falsifier_failure(stop_reason, stop_details)
        if failure is None:
            findings, parse_status = parse_findings(text)
        else:
            findings, parse_status = [], str(failure["parse_status"])
        verdict = summary(findings, parse_status)
        directory = payload_dir(payload, output_root)
        directory.mkdir(parents=True, exist_ok=True)
        list_cost = next(
            (paper["list_cost_usd"] for paper in projection["papers"] if paper["cell"] == cell),
            None,
        )
        call = {
            "schema": "phase1j-falsifier-call/1",
            "cell": cell,
            **marks,
            "model": model,
            "provider": PROVIDER,
            "billing": BATCH_BILLING,
            "batch_id": batch_id,
            "batch_discount": discount,
            "batch_discount_source": batch_cfg.get("source"),
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": now_func().isoformat(timespec="seconds"),
            "pdf_path": payload["pdf_path"],
            "pdf_sha256": payload["pdf_sha256"],
            "pdf_bytes": payload["pdf_bytes"],
            "records_chars": payload["records_chars"],
            "max_tokens": int(max_tokens),
            "output_effort": OUTPUT_EFFORT,
            "temperature_sent": False,
            "stop_reason": stop_reason,
            "stop_details": stop_details,
            "falsifier_failure": failure,
            "projected_list_cost_usd": list_cost,
            "cost_usd": round(cost, 6),
            "claude_api_total_after_usd": round(budget.prior_usd, 6),
            "parse_status": parse_status,
            "token_usage": row,
        }
        (directory / "response.txt").write_text(text, encoding="utf-8")
        (directory / "call.json").write_text(json.dumps(call, indent=1) + "\n", encoding="utf-8")
        findings_payload = {
            "schema": "phase1j-falsifier-findings/1",
            "cell": cell,
            "model": model,
            "billing": BATCH_BILLING,
            "batch_id": batch_id,
            "parse_status": parse_status,
            "clean": verdict["clean"],
            "stop_reason": stop_reason,
            "falsifier_failure": failure,
            "verdict_basis": "falsifier_failure" if failure else "findings",
            "summary": verdict,
            "findings": findings,
            "note": (
                "findings are kept exactly as the model returned them; a batch id"
                " is recorded so the call can be audited on the provider side"
            ),
        }
        findings_payload = mark_diagnostic_findings(findings_payload, payload)
        (directory / "findings.json").write_text(
            json.dumps(findings_payload, indent=1) + "\n", encoding="utf-8"
        )
        Path(usage_ledger).parent.mkdir(parents=True, exist_ok=True)
        with Path(usage_ledger).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=str) + "\n")
        results.append({
            "cell": cell,
            **marks,
            **({"error_free": bool(verdict["clean"])} if marks else {}),
            "billing": BATCH_BILLING,
            "clean": findings_payload["clean"],
            "n_findings": len(findings),
            "parse_status": parse_status,
            "stop_reason": stop_reason,
            "falsifier_failure": failure,
            "cost_usd": round(cost, 6),
        })
    for cell, payload in by_id.items():
        write_failure(payload, "missing", "no result returned for this custom_id")
    return {
        "dry_run": False,
        "batch_id": batch_id,
        "n_requests": len(batch_requests),
        "diagnostic_cells": diagnostic_cells,
        "n_results": len(results),
        "results": results,
        "polls": len(polls),
        "elapsed_seconds": round((now_func() - started).total_seconds(), 1),
        "usage": {
            "cost_usd": round(total_cost, 6),
            "batch_discount": discount,
            "batch_discount_source": batch_cfg.get("source"),
        },
        "claude_api_total_after_usd": round(budget.prior_usd, 6),
        "projected_list_cost_usd": projection["projected_list_cost_usd"],
        "batch_meta_path": str(meta_path),
        "usage_ledger": str(usage_ledger),
    }


def record_disagreement(cell: str, index: int, text: str, output_root: Path = OUTPUT_ROOT,
                        diagnostic: bool = False) -> dict:
    """Add DSH's disagreement beside one finding; never edit or drop the finding.

    With diagnostic=True the finding is one of a diagnostic read, whose record
    is kept apart (<output root>/_diagnostic/<cell>/). That record's note says
    a disagreement goes beside the finding, and without this there was no way
    to put one there. Nothing else in the record changes: it stays marked
    diagnostic, and clean stays false.
    """
    directory = output_dir_for(cell, output_root, diagnostic=diagnostic)
    path = directory / "findings.json"
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise FalsifierError("no findings.json for " + cell + " at " + str(path))
    findings = payload.get("findings") or []
    if not isinstance(findings, list) or not (0 <= int(index) < len(findings)):
        raise FalsifierError(
            "disagreement index " + str(index) + " is outside the " + str(len(findings))
            + " finding(s) recorded for " + cell
        )
    disagreement = {
        "by": "DSH",
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "text": str(text),
    }
    findings[int(index)]["disagreement"] = disagreement
    payload["findings"] = findings
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    result = {"cell": cell, "index": int(index), "disagreement": disagreement}
    if diagnostic:
        result["diagnostic"] = True
    return result


def load_env_key() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    env_path = ROOT / ".env"
    if env_path.is_file():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("ANTHROPIC_API_KEY="):
                    return line.split("=", 1)[1].strip()
        except OSError:
            return None
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", default=[],
                        help="a released run directory (repeat for several papers)")
    parser.add_argument("--run", action="store_true",
                        help="actually call the model (spends money, cap US$65)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch", action="store_true",
                        help="send all calls as ONE Message Batch and poll until it ends")
    parser.add_argument("--poll-seconds", type=float, default=15.0,
                        help="seconds between Message Batch status polls")
    parser.add_argument("--max-wait-seconds", type=float, default=86400.0,
                        help="refuse after waiting this long for the batch to end")
    parser.add_argument("--check-cap-usd", type=float, default=None,
                        help="refuse when the list-price projection with the full "
                             "output cap passes this check cap")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--cap-usd", type=float, default=CAP_USD)
    parser.add_argument("--claude-ledger", action="append", default=[],
                        help="an extra recorded Claude API ledger counted toward the "
                             "cap, in addition to runs/phase1j_claude_cap_register.json")
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--usage-ledger", default=str(USAGE_LEDGER))
    parser.add_argument("--disagree", action="append", default=[],
                        help="CELL:INDEX:TEXT -- record a disagreement beside a finding")
    parser.add_argument("--diagnostic", action="store_true",
                        help="also read a finished paper that was not released; its "
                             "record goes under <output root>/_diagnostic/<cell>/, is "
                             "marked diagnostic and is never a release verdict")
    args = parser.parse_args(argv)
    if not args.run_dir and not args.disagree:
        parser.error("nothing to do: pass --run-dir and/or --disagree")
    spend = bool(args.run) and not bool(args.dry_run)
    pricing, pricing_source = load_pricing()
    batch_cfg = load_batch_pricing()
    client = None
    key = load_env_key()
    if not key and spend:
        print("REFUSING: ANTHROPIC_API_KEY is not set; nothing spent", file=sys.stderr)
        return 2
    try:
        import anthropic

        if key:
            client = anthropic.Anthropic(api_key=key)
    except ImportError:
        if spend:
            print(
                "REFUSING: the anthropic SDK is not installed; nothing spent",
                file=sys.stderr,
            )
            return 2
        client = None
    results: list[dict] = []
    total = 0.0
    try:
        if args.batch:
            summary = run_batch_papers(
                [Path(path) for path in args.run_dir],
                client=client,
                model=args.model,
                max_tokens=args.max_tokens,
                output_root=Path(args.output_root),
                usage_ledger=Path(args.usage_ledger),
                cap_usd=args.cap_usd,
                pricing=pricing,
                ledger_paths=[Path(path) for path in args.claude_ledger],
                batch_pricing=batch_cfg,
                poll_seconds=args.poll_seconds,
                max_wait_seconds=args.max_wait_seconds,
                check_cap_usd=args.check_cap_usd,
                dry_run=not spend,
                diagnostic=bool(args.diagnostic),
            )
            if not summary.get("dry_run"):
                total = float((summary.get("usage") or {}).get("cost_usd") or 0.0)
            print(json.dumps({
                "pricing_source": pricing_source,
                "model": args.model,
                "batch": summary,
            }, indent=1, default=str))
        else:
            for run_dir in args.run_dir:
                result = run_paper(
                    Path(run_dir),
                    client=client,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    output_root=Path(args.output_root),
                    usage_ledger=Path(args.usage_ledger),
                    cap_usd=args.cap_usd,
                    pricing=pricing,
                    ledger_paths=[Path(path) for path in args.claude_ledger],
                    dry_run=not spend,
                    diagnostic=bool(args.diagnostic),
                )
                results.append(result)
                total += float(result.get("cost_usd") or 0.0)
            for item in args.disagree:
                parts = str(item).split(":", 2)
                if len(parts) != 3:
                    raise FalsifierError(
                        "--disagree must be CELL:INDEX:TEXT, got " + repr(item)
                    )
                results.append(
                    record_disagreement(
                        parts[0], int(parts[1]), parts[2], Path(args.output_root),
                        diagnostic=bool(args.diagnostic),
                    )
                )
            print(json.dumps({
                "spent_usd": round(total, 6),
                "pricing_source": pricing_source,
                "model": args.model,
                "results": results,
            }, indent=1))
        return 0
    except FalsifierBudgetError as exc:
        print("REFUSING: " + str(exc), file=sys.stderr)
        return 3
    except FalsifierError as exc:
        print("REFUSING: " + str(exc), file=sys.stderr)
        return 2




if __name__ == "__main__":
    sys.exit(main())
