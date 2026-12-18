"""The in-pipeline finalize: the released PDF is this stage's output.

Phase 1c released a paper whose PDF was built AFTER its run: the released
paper.pdf (18:03) was newer than run_status.json (18:00), because
scripts/drop_unverifiable_references.py re-rendered the paper and deleted
citation tokens outside the pipeline. Integrity was measured on a paper the
pipeline did not produce.

Phase 1d section 3 moves every step that produces the released PDF into
VERIFYING. finalize_manuscript runs ONCE, at the START of the stage, before
the invariant battery, and in this order:

(a) regenerate numbers.tex from results.json/data_report.json with the
    current number types, and regenerate tables/*.tex;
(b) verify every reference from inside the pipeline and, for a reference
    verification cannot find, rewrite the sentence that cites it (never
    delete only the citation token); apply the prose-decimal rule that
    shares its rewrite hook with the numbers track;
(c) run the deterministic checks: manuscript checks, number audit, figure
    contract, and (after the compile) the PDF-text integrity check;
(d) compile once with compile_and_repair and record errors_after;
(e) if the render this stage produces differs from the render already on
    disk, save the earlier one as paper_diagnostic.pdf (a diagnostic, never
    a release) and keep the stage's own output as paper.pdf.

No script may edit paper.tex or paper.pdf after the run. The deleted
scripts/drop_unverifiable_references.py is gone; a test asserts it stays
gone.

The function never fails a run that produced no manuscript: the
fail-closed no-manuscript paths live elsewhere (primary_analysis_failed,
partial analysis). It returns ran=False and the release decision is
unchanged. On a run that DID produce a manuscript, a finalize that cannot
complete is a release signal (finalize_error), because the released PDF
would then be a render the pipeline did not finish.

Idempotent and checkpoint-safe: every step regenerates from the run's own
artifacts, so running it twice produces the same files; the orchestrator
skips it entirely once VERIFYING is in completed_stages.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

#: A paper.tex shorter than this is not a manuscript. The Writer stub the
#: end-to-end tests install is about 230 characters; a catastrophic Writer
#: truncation is recovered as a fragment. Neither deserves a release render.
MIN_MANUSCRIPT_CHARS = 2000

#: Attempts at rewriting a sentence before the approved rule deletes it.
DEFAULT_REWRITE_ATTEMPTS = 2

#: A released paper needs at least this share of its references verified.
DEFAULT_MIN_VERIFIED_SHARE = 0.90

LogFn = Callable[[str], None]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _noop_log(message: str) -> None:
    """Default log sink: finalize must not need a logger to be callable."""
    del message


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_json(path: str, payload: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    os.replace(tmp, path)


def _write_once(path: str, text: str) -> None:
    """Write a traceability copy only if it is not already there."""
    if os.path.exists(path):
        return
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError:
        pass


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _sha256_file(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None




class _TransformChain:
    """Phase 1g section 2.2/2.3: one hash chain over every manuscript transform.

    Each step records the sha256 of paper.tex before and after it runs, the
    bytes it wrote (a chain_steps/ snapshot, for the compile fallback's
    bisection), and the fingerprints of its own changes: each accepted style
    rewrite's after-text, each registry label it wrote, and each consistency
    fix it applied.  The chain breaks when

    * a step's recorded input is not the previous step's output;
    * a step's output does not contain its own fingerprints;
    * a later step removes an earlier fingerprint without recording which and
      why (a recorded supersession is not a break);
    * the final paper.tex does not contain every fingerprint the chain says
      survived; or
    * a surviving accepted style rewrite is not in the released PDF text.

    A broken chain sets transform_not_applied, a fail-closed release fact.
    """

    def __init__(self, output_dir: str, initial_sha: Optional[str]):
        self.output_dir = output_dir
        self.initial_sha = initial_sha or ""
        self.steps: list = []
        self.broken = False
        self.why: list = []
        self._pending_sha: Optional[str] = None
        self._pending_text: Optional[str] = None
        self._started = False
        self.last_output: Optional[str] = self.initial_sha
        self._final: Optional[dict] = None
        self.fingerprints: list = []
        self._alive: list = []

    def _sha(self) -> str:
        return _sha256_file(os.path.join(self.output_dir, "paper.tex")) or ""

    def _text(self) -> str:
        return _read_text(os.path.join(self.output_dir, "paper.tex")) or ""

    def _flag(self, message: str) -> None:
        self.broken = True
        if message not in self.why:
            self.why.append(message)

    def begin(self) -> None:
        """Snapshot the file immediately before a step runs."""
        self._pending_sha = self._sha()
        self._pending_text = self._text()

    def _snapshot(self, step: str) -> None:
        """Keep the bytes each step wrote so the fallback can bisect the chain."""
        directory = os.path.join(self.output_dir, "chain_steps")
        try:
            os.makedirs(directory, exist_ok=True)
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(step))
            path = os.path.join(directory, "%02d_%s.tex" % (len(self.steps), safe))
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self._text())
        except OSError:
            return

    def end(
        self,
        step: str,
        reported_changes: int = 0,
        detail: Optional[dict] = None,
        fingerprints: Optional[list] = None,
        removal_reason: str = "",
        break_reason: str = "",
    ) -> dict:
        """Record one step. Call immediately AFTER the step's writes.

        fingerprints are the step's own changes: [{"kind", "text"}].  Each must
        still be present in the step's output.  removal_reason says why a later
        step may have rewritten an earlier span; when it is set the loss is
        recorded as a supersession instead of breaking the chain.  break_reason
        marks a step that discards work (the compile fallback): the chain breaks.
        """
        before = self._pending_sha if self._pending_sha is not None else self._sha()
        before_text = self._pending_text
        self._pending_sha = None
        self._pending_text = None
        if not self._started:
            if self.initial_sha and before != self.initial_sha:
                self._flag("paper.tex changed outside the chain before step " + str(step))
            self._started = True
        elif self.last_output is not None and before != self.last_output:
            self._flag("paper.tex changed outside the chain before step " + str(step))
        after = self._sha()
        entry = {
            "step": str(step),
            "input_sha256": before,
            "output_sha256": after,
            "changed": bool(before != after),
            "reported_changes": int(reported_changes or 0),
            "detail": detail or {},
            "fingerprints": [],
            "fingerprints_removed": [],
        }
        if entry["reported_changes"] and before == after:
            self._flag(
                "step " + str(step) + " reported " + str(entry["reported_changes"])
                + " change(s) but wrote identical bytes"
            )
        new_text = _fingerprint_normalise(self._text())
        # The step's own fingerprints must survive its own write. A change of
        # case only is a match (J22), recorded as a case edit.
        for item in fingerprints or []:
            if not isinstance(item, dict):
                continue
            value = _fingerprint_normalise(str(item.get("text") or ""))
            if not value:
                continue
            before_value = _fingerprint_normalise(str(item.get("before") or ""))
            record = {
                "step": str(step),
                "kind": str(item.get("kind") or "edit"),
                "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                "text": value[:4000],
                "before_text": before_value[:4000],
                "preview": value[:120],
                "probes": _pdf_probes(value),
            }
            entry["fingerprints"].append(record)
            self.fingerprints.append(record)
            present, case_only = _fingerprint_contains(new_text, value)
            if present:
                self._alive.append(record)
                if case_only:
                    record["case_only_match"] = True
                    entry.setdefault("fingerprints_case_edited", []).append(
                        {
                            "sha256": record["sha256"],
                            "step": str(step),
                            "kind": record["kind"],
                            "edit": "case only",
                        }
                    )
            else:
                self._flag(
                    "step " + str(step) + " reported a fingerprint its output does not contain"
                )
        # Earlier fingerprints the step rewrote must be recorded with the edit
        # it made (which one and what it became). A blanket reason alone does
        # not count; the step's own diff is the evidence.
        lost = [
            item
            for item in list(self._alive)
            if not _fingerprint_contains(new_text, item["text"])[0]
        ]
        for item in lost:
            try:
                self._alive.remove(item)
            except ValueError:
                pass
            edit = _fingerprint_edit(before_text, new_text, item["text"])
            removal = {
                "sha256": item["sha256"],
                "step": item["step"],
                "kind": item["kind"],
                "removed_in_step": str(step),
                "reason": removal_reason or "",
                "edit": edit,
            }
            entry["fingerprints_removed"].append(removal)
            if break_reason:
                self._flag(break_reason)
            elif edit is None:
                self._flag(
                    "step " + str(step) + " removed a fingerprint from step "
                    + str(item["step"]) + " without recording the edit it made"
                )
        self._snapshot(step)
        self.steps.append(entry)
        self.last_output = after
        return entry

    def state(self) -> dict:
        return {
            "steps": [],
            "broken": False,
            "why": "",
            "initial_sha256": self.initial_sha,
            "fingerprints": [],
            "alive_fingerprints": [],
        }

    def _pdf_probe_check(self) -> None:
        """Every surviving edit must MATCH the released PDF better than its input.

        Phase 1h section 3 (J23): a probe that only asks "does any window
        match" cannot tell a landed rewrite from a discarded one, because
        most of an eight-word window is unchanged text the unrewritten
        paragraph still prints.  A rewrite has landed when its after-text
        matches the PDF better than its before-text does; the comparison is
        on the same word windows.  Labels and consistency fixes are checked
        the same way, never only style rewrites.
        """
        pdf_path = os.path.join(self.output_dir, "paper.pdf")
        if not os.path.exists(pdf_path):
            return
        pdf_text = _released_pdf_text_for_probes(pdf_path)
        if not pdf_text:
            return
        for item in self._alive:
            kind = str(item.get("kind") or "")
            if kind not in ("style_rewrite", "name_label", "machine_token", "consistency_fix"):
                continue
            before = str(item.get("before_text") or "")
            after = str(item.get("text") or "")
            if not after:
                continue
            if _rewrite_discarded(before, after, pdf_text):
                self._flag(
                    "an accepted " + kind + " is not in the released PDF: "
                    + str(item.get("preview") or "")[:120]
                )

    def finalise(self) -> dict:
        if self._final is not None:
            return dict(self._final)
        final = self._sha()
        final_text = _fingerprint_normalise(self._text())
        if self.last_output is not None and final != self.last_output:
            self._flag("paper.tex differs from the chain's last recorded output")
        if not self.steps:
            self._flag("no manuscript transformation was recorded")
        missing = [
            item
            for item in self._alive
            if not _fingerprint_contains(final_text, item["text"])[0]
        ]
        for item in missing:
            self._flag(
                "the final paper.tex does not contain fingerprint from step "
                + str(item.get("step")) + " (" + str(item.get("kind")) + ")"
            )
        if not missing:
            self._pdf_probe_check()
        self._final = {
            "steps": self.steps,
            "broken": self.broken,
            "why": "; ".join(self.why),
            "initial_sha256": self.initial_sha,
            "final_sha256": final,
            "fingerprints": self.fingerprints,
            "alive_fingerprints": self._alive,
        }
        return dict(self._final)


def _fingerprint_normalise(text: str) -> str:
    """Whitespace/quote-insensitive form for fingerprint containment checks."""
    value = (text or "").replace("­", "")
    value = " ".join(value.split())
    return value


def _fingerprint_contains(text: str, fingerprint: str) -> tuple[bool, bool]:
    """(present, case_only): containment, case-insensitive where only case differs.

    Phase 1h section 3 (J22): a registry-label pass writes a label in lower
    case mid-sentence while the recorded fingerprint keeps the registry's
    capital, which broke the chain on case alone in 4 of 34 replays. A change
    of case only is a matched fingerprint, recorded as such; any other
    difference is not a match.
    """
    value = _fingerprint_normalise(fingerprint)
    if not value:
        return True, False
    if value in _fingerprint_normalise(text):
        return True, False
    if value.casefold() in _fingerprint_normalise(text).casefold():
        return True, True
    return False, False


def _fingerprint_edit(
    before_text: Optional[str], after_text: str, fingerprint: str
) -> Optional[dict[str, Any]]:
    """The edit a later step made to an earlier fingerprint (J22).

    A blanket reason is not a record. This finds the step's own diff region
    that contains the fingerprint and returns the replacement text it wrote;
    a deletion with no replacement returns None (a discarded edit breaks the
    chain unless the caller names a break reason).
    """
    if before_text is None:
        return None
    import difflib

    old = before_text or ""
    new = after_text or ""
    value = _fingerprint_normalise(fingerprint)
    if not value:
        return None
    position = old.find(value)
    if position < 0:
        folded = value.casefold()
        position = old.casefold().find(folded)
    if position < 0:
        return None
    # Diff at paragraph granularity: the recorded chain's steps edit paragraphs,
    # and a character-level diff of a 40KB manuscript per lost fingerprint is
    # quadratic (370s on the ITR replay). The replacement is the after-side
    # paragraph block the step wrote for the paragraph that held the edit.
    old_paragraphs = _paragraph_units(old)
    new_paragraphs = _paragraph_units(new)
    old_offset = 0
    old_index = -1
    for index, paragraph in enumerate(old_paragraphs):
        length = len(paragraph) + 2
        if old_offset <= position < old_offset + length:
            old_index = index
            break
        old_offset += length
    if old_index < 0:
        return None
    matcher = difflib.SequenceMatcher(
        a=old_paragraphs, b=new_paragraphs, autojunk=False
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if not (i1 <= old_index < i2):
            continue
        if tag in ("replace", "insert") and j2 > j1:
            replacement = "\n\n".join(new_paragraphs[j1:j2])
            return {
                "op": tag,
                "removed": "\n\n".join(old_paragraphs[i1:i2])[:600],
                "replacement": replacement[:600],
            }
        return None
    return None


def _pdf_clean(text: str) -> str:
    """LaTeX-free, case-folded text for the released-PDF fingerprint probe."""
    value = unicodedata.normalize("NFKD", text or "")
    for source, target in (
        ("\u2019", "'"),
        ("\u2018", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2013", "-"),
        ("\u2014", "-"),
        ("\u2212", "-"),
    ):
        value = value.replace(source, target)
    for _round in range(8):
        with_commands = re.sub(
            r"\\[A-Za-z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " \u00a7 ", value
        )
        if with_commands == value:
            break
        value = with_commands
    value = value.replace("{", " ").replace("}", " ").replace("\\", " ")
    value = re.sub("[^A-Za-z0-9'\u00a7]+", " ", value)
    return " " + " ".join(value.lower().split()) + " "


def _word_pattern(word: str) -> str:
    """One probe word, tolerant of the PDF's own hyphen line-wraps.

    Phase 1i round-2: x4college's accepted style rewrite begins
    "selection-on-observables", which extracted PDF text carries as a
    hyphenated word broken across a line. The old probe escaped the hyphen
    inside a single token, so a rewrite that IS in the PDF was reported
    missing and the transform chain was falsely broken.
    """
    pieces = [piece for piece in str(word).split("-") if piece]
    if len(pieces) <= 1:
        return re.escape(str(word))
    return r"(?:-\s*|\s+)".join(re.escape(piece) for piece in pieces)


def _window_pattern(chunk: list[str]) -> str:
    parts: list[str] = []
    for word in chunk:
        if word == "\u00a7":
            parts.append(r"\S+(?:\s+\S+){0,2}")
        else:
            parts.append(_word_pattern(word))
    return r"(?<!\S)" + r"\s+".join(parts) + r"(?!\S)"


def _pdf_probes(text: str, window: int = 8, limit: int = 12) -> list[str]:
    """Word windows that must survive into the released PDF text.

    The section sign stands for a LaTeX-locked value (a rendered number,
    citation or math), so the probe allows any short run of PDF words there.
    The windows start at the beginning of the rewrite: a rollback removes the
    whole rewrite, while a later recorded edit supersedes the fingerprint
    before this check runs.  A rewrite shorter than one window is one probe.
    """
    cleaned = _pdf_clean(text)
    words = cleaned.split()
    probes: list[str] = []
    if not words:
        return probes
    if len(words) < window:
        return [_window_pattern(words)]
    for start in range(0, min(len(words), 120) - window + 1):
        probes.append(_window_pattern(words[start:start + window]))
        if len(probes) >= limit:
            break
    return probes


def _pdf_probe_scores(before: str, after: str, pdf_text: str) -> tuple[int, int]:
    """(after-score, before-score): matching word windows against the PDF.

    Phase 1h section 3 (J23). The probe is the same set of short word windows
    with wildcards where a LaTeX-locked value renders. A landed rewrite raises
    the score: the PDF matches its after-text better than its before-text.
    """
    if not pdf_text:
        return 0, 0

    def score(text: str) -> int:
        probes = _pdf_probes(text) if text else []
        return sum(1 for probe in probes if re.search(probe, pdf_text))

    return score(after), score(before)


def _rewrite_landed(before: str, after: str, pdf_text: str) -> bool:
    """Whether the rewrite's after-text matches the PDF better than its before.

    This is the J23 fact: a discarded rewrite's after-text does not match the
    PDF better than the text it was supposed to replace, so it is not landed.
    (Ties are "not landed" here: the released PDF does not favour the edit.)
    """
    after_score, before_score = _pdf_probe_scores(before, after, pdf_text)
    return after_score > before_score


def _rewrite_discarded(before: str, after: str, pdf_text: str) -> bool:
    """Whether the released PDF matches the BEFORE text better than the edit.

    The chain uses this narrower test so a tie cannot break a released cell:
    only evidence that the page still reads as the pre-edit text (a rollback /
    restore) breaks the chain.
    """
    after_score, before_score = _pdf_probe_scores(before, after, pdf_text)
    return before_score > after_score


def _released_pdf_text_for_probes(pdf_path: str) -> str:
    try:
        text, _pages = _extract_pdf_text(pdf_path)
    except Exception:  # noqa: BLE001 - an unreadable PDF is reported by compile
        return ""
    return _pdf_clean(text)


def _written_paragraph_for_fingerprint(
    written_text: str, after: str, before: str
) -> Optional[str]:
    """The paragraph the style step actually wrote for one accepted rewrite.

    Phase 1h round-1 F1: style_pass.json records the accepted paragraph BEFORE
    the style pass's own targeted repair / global duplicate-sentence edit runs,
    so the recorded after-text is not what the step wrote (3/24, 2/25, 1/27 and
    4/23 accepted rewrites in the round-1 cells). The chain must fingerprint the
    written text or it flags its own step. Match by the before/after prefix
    first, then by paragraph similarity; a rewrite that cannot be resolved is
    not fingerprinted (it did not survive its own step).
    """
    import difflib

    if not written_text:
        return after
    written_norm = _fingerprint_normalise(written_text)
    after_norm = _fingerprint_normalise(after)
    if after_norm and after_norm in written_norm:
        return after
    for candidate in (before, after):
        marker = _fingerprint_normalise(candidate)[:80]
        if not marker:
            continue
        for paragraph in _paragraph_units(written_text):
            if marker in _fingerprint_normalise(paragraph):
                return paragraph
    best: Optional[str] = None
    best_ratio = 0.0
    for paragraph in _paragraph_units(written_text):
        paragraph_norm = _fingerprint_normalise(paragraph)
        if not paragraph_norm:
            continue
        for candidate in (before, after):
            ratio = difflib.SequenceMatcher(
                None, _fingerprint_normalise(candidate), paragraph_norm
            ).ratio()
            if ratio > best_ratio:
                best_ratio, best = ratio, paragraph
    return best if best_ratio >= 0.5 else None


def _style_fingerprints(record: dict, written_text: Optional[str] = None) -> list:
    """Each accepted, byte-changed style rewrite is one fingerprint (J3/J22).

    When written_text is given (finalize always passes the step's output), the
    fingerprint is the paragraph the step actually wrote, not the pre-repair
    record; this is what makes the chain's own-step check honest for the style
    pass's targeted repair and global edits (round-1 F1).
    """
    out = []
    for item in (record or {}).get("paragraphs") or []:
        if not isinstance(item, dict):
            continue
        after = _fingerprint_normalise(str(item.get("after") or ""))
        before = _fingerprint_normalise(str(item.get("before") or ""))
        if not (item.get("accepted") and after and after != before):
            continue
        text = item.get("after")
        if written_text is not None:
            resolved = _written_paragraph_for_fingerprint(
                written_text, str(item.get("after") or ""), str(item.get("before") or "")
            )
            if resolved is None:
                continue
            text = resolved
        out.append(
            {"kind": "style_rewrite", "text": text, "before": item.get("before")}
        )
    return out


def _name_label_fingerprints(record: dict) -> list:
    """Every registry label the label pass actually wrote is one fingerprint."""
    out = []
    for token, entry in ((record or {}).get("by_token") or {}).items():
        label = ""
        if isinstance(entry, dict):
            label = str(entry.get("label") or "")
        if label and str(label) != str(token):
            out.append(
                {"kind": "name_label", "text": label, "before": str(token)}
            )
    machine = (record or {}).get("machine_tokens") or {}
    for token, entry in (machine.get("replacements") or {}).items() if isinstance(machine, dict) else []:
        if isinstance(entry, dict) and entry.get("label"):
            label = str(entry["label"])
            if label != str(token):
                out.append(
                    {"kind": "machine_token", "text": label, "before": str(token)}
                )
    return out


def _consistency_fingerprints(record: dict) -> list:
    """Each consistency fix that actually changed bytes is one fingerprint.

    Phase 1h section 3 (J3): a rejected rewrite returned the original sentence
    and used to be spliced back and marked "fixed"; 41 of 42 "fixes" in the
    five I11 cells were byte-identical no-ops. Only changed text is an edit.
    """
    out = []
    for finding in (record or {}).get("findings") or []:
        if not isinstance(finding, dict):
            continue
        if str(finding.get("status") or "").lower() not in ("fixed", "applied", "written"):
            continue
        text = _fingerprint_normalise(str(finding.get("rewritten_sentence") or ""))
        original = _fingerprint_normalise(str(finding.get("original_sentence") or ""))
        if text and len(text) > 3 and text != original:
            out.append(
                {
                    "kind": "consistency_fix",
                    "text": finding.get("rewritten_sentence"),
                    "before": finding.get("original_sentence") or "",
                }
            )
    return out


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _finalize_config(config: Optional[dict]) -> dict:
    verification = (config or {}).get("verification") or {}
    return verification.get("finalize") or {}


def manuscript_present(output_dir: str) -> tuple[bool, str]:
    """Whether this run produced a manuscript worth a release render.

    The fail-closed no-manuscript paths are primary_analysis_failed and a
    partial analysis; they must not be turned into finalize failures. This
    guard is what separates them.
    """
    tex = _read_text(os.path.join(output_dir, "paper.tex"))
    if tex is None:
        return False, "paper.tex not found"
    stripped = tex.strip()
    if len(stripped) < MIN_MANUSCRIPT_CHARS:
        return (
            False,
            "paper.tex is "
            + str(len(stripped))
            + " characters, below the "
            + str(MIN_MANUSCRIPT_CHARS)
            + "-character manuscript floor (stub or recovered fragment)",
        )
    return True, ""


def _load_artifacts(ctx: Any, output_dir: str) -> tuple[dict, dict]:
    """The run's own numbers sources, from context first, disk second.

    Phase 1i round-1 fix: results["calibration"] is canonicalised (the
    calibrated block promoted over the raw one) at this seam too, and the
    recorded results.json is rewritten when that changes it, so finalize's
    released-fact recompute reads the same block it stored. The call is
    idempotent; failures are recorded on the context, never raised.
    """
    results = getattr(ctx, "results_object", None)
    results_from_disk = False
    if not isinstance(results, dict) or not results:
        results = _read_json(os.path.join(output_dir, "results.json")) or {}
        results_from_disk = True
    if isinstance(results, dict) and results:
        try:
            from src.itr_contract import ensure_itr_contract

            spec = _read_json(os.path.join(output_dir, "research_spec.json")) or {}
            contracted = ensure_itr_contract(results, spec, output_dir=output_dir)
            if isinstance(contracted, dict):
                results = contracted
                results_from_disk = True
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            errors = getattr(ctx, "errors", None)
            if isinstance(errors, list):
                errors.append(
                    "ITR record contract failed in finalize: " + str(exc)
                )
    if isinstance(results, dict) and results:
        try:
            from src.analysis_helpers import ensure_canonical_calibration

            canonical = ensure_canonical_calibration(results)
            if isinstance(canonical, dict) and canonical is not results:
                results = canonical
                results_from_disk = True
            elif isinstance(canonical, dict) and canonical != _read_json(
                os.path.join(output_dir, "results.json")
            ):
                results = canonical
                results_from_disk = True
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            errors = getattr(ctx, "errors", None)
            if isinstance(errors, list):
                errors.append(
                    "probability calibration canonicalisation failed in "
                    "finalize: " + str(exc)
                )
    if isinstance(results, dict) and results:
        try:
            # Phase 1i round-3: a DIF block's n is the listwise-analysed
            # count (the round-2 psy_hsls paper printed 7,977 where the
            # figure note and group counts say 7,694). Idempotent producer
            # guard; the discarded value is kept on the block.
            from src.analysis_helpers import ensure_dif_n_consistent

            corrected = ensure_dif_n_consistent(results)
            if isinstance(corrected, dict) and corrected is not results:
                results = corrected
                results_from_disk = True
            elif isinstance(corrected, dict) and corrected != _read_json(
                os.path.join(output_dir, "results.json")
            ):
                results = corrected
                results_from_disk = True
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            errors = getattr(ctx, "errors", None)
            if isinstance(errors, list):
                errors.append(
                    "DIF n guard failed in finalize: " + str(exc)
                )
    if isinstance(results, dict) and results:
        try:
            import copy
            from src.analysis_output_contract import ensure_measurement_rules

            before_rules = copy.deepcopy(results)
            ruled = ensure_measurement_rules(results)
            if isinstance(ruled, dict) and ruled != before_rules:
                results = ruled
                results_from_disk = True
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            errors = getattr(ctx, "errors", None)
            if isinstance(errors, list):
                errors.append(
                    "measurement rules contract failed in finalize: " + str(exc)
                )
    if results_from_disk and isinstance(results, dict) and results:
        try:
            path = os.path.join(output_dir, "results.json")
            if _read_json(path) != results:
                _write_json(path, results)
        except OSError as exc:  # noqa: BLE001 - a failed rewrite is logged
            errors = getattr(ctx, "errors", None)
            if isinstance(errors, list):
                errors.append(
                    "could not persist canonical results.json in finalize: "
                    + str(exc)
                )
    data_report = getattr(ctx, "data_report", None)
    if not isinstance(data_report, dict) or not data_report:
        data_report = _read_json(os.path.join(output_dir, "data_report.json")) or {}
    return results, data_report


def _released_dangling_citation_keys(output_dir: str) -> list[str]:
    r"""\cite keys in the RELEASED paper.tex that references.bib does not define.

    Phase 1i round-1 fix: the invariant battery used to audit a stale
    paper.tex.orig-latex backup (which carried pre-repair keys) and reported
    dangling citations on all ten cells; the released paper.tex had none. This
    closing check reads the released file only, and the caller turns a genuine
    finding into the approved blocking fact citation_outside_bibliography, so a
    released paper can never print "?".
    """
    from src.manuscript_linter import _BIB_ENTRY, cited_keys

    tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
    bib = _read_text(os.path.join(output_dir, "references.bib")) or ""
    cited = set(cited_keys(tex))
    cited.discard("*")
    return sorted(cited - set(_BIB_ENTRY.findall(bib)))


def _apply_released_citation_fact(
    result: dict[str, Any], output_dir: str, log: LogFn
) -> list[str]:
    """Record (and block on) dangling keys in the released manuscript."""
    try:
        dangling = _released_dangling_citation_keys(output_dir)
    except Exception as exc:  # noqa: BLE001 - the fact is never silently skipped
        result.setdefault("fail_closed", {})["citation_outside_bibliography"] = True
        log("Finalize (b): could not check released citation keys: " + str(exc))
        return []
    citation_keys = result.get("citation_keys")
    if isinstance(citation_keys, dict):
        citation_keys["dangling_released"] = dangling
    if dangling:
        result.setdefault("fail_closed", {})[
            "citation_outside_bibliography"
        ] = True
        log(
            "Finalize (b): released paper.tex cites keys with no references.bib "
            "entry: " + ", ".join(dangling[:10])
        )
    return dangling


def _numbers_tex_keys(output_dir: str) -> list[str]:
    """Every key numbers.tex defines, for the PDF raw-key scan."""
    text = _read_text(os.path.join(output_dir, "numbers.tex")) or ""
    return re.findall(r"\\csname\s+num@([^\s\\{}]+)", text)


def _as_finding(item: Any, source: str) -> dict:
    """Normalise one finding from any track's check into one shape."""
    if isinstance(item, dict):
        finding = dict(item)
        finding.setdefault("code", "unspecified")
        finding.setdefault("severity", "major")
        finding.setdefault("message", finding.get("detail") or finding.get("snippet") or "")
        finding["source"] = source
        return finding
    return {
        "code": str(item),
        "severity": "major",
        "message": str(item),
        "source": source,
    }


def _extract_pdf_text(path: str) -> tuple[str, int]:
    """Indirection so tests can substitute an extraction without a PDF."""
    from src.pdf_integrity import extract_pdf_text

    return extract_pdf_text(path)


# ---------------------------------------------------------------------------
# (a) numbers.tex and tables are regenerated from the run's own artifacts
# ---------------------------------------------------------------------------


def _regenerate_numbers(
    results: dict, data_report: dict, output_dir: str, log: LogFn
) -> dict:
    """Rewrite numbers.tex with the CURRENT number types.

    The Writer wrote numbers.tex before the paper was written; Phase 1d
    changed how a bounded statistic, a count and a negative are rendered, so
    the file the paper cites must be rebuilt from results.json rather than
    trusted from the WRITING stage.
    """
    from src.numbers import inventory, primary_result_keys, render_macros

    # Phase 1f H13: the spec's primary-analysis keys must survive the macro cap,
    # or the abstract fallback cannot be built from this file.
    spec = _read_json(os.path.join(output_dir, "research_spec.json"))
    entries = inventory(
        results, data_report, required_keys=primary_result_keys(spec)
    )
    rendered = render_macros(entries)
    path = os.path.join(output_dir, "numbers.tex")
    before = _read_text(path)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(rendered)
    changed = before != rendered
    log(
        "Finalize (a): regenerated numbers.tex with "
        + str(len(entries))
        + " key(s)"
        + ("" if changed else " (identical to the Writer stage)")
    )
    return {
        "n_entries": len(entries),
        "changed": changed,
        "path": path,
        "sha256": _sha256_text(rendered),
    }


def _regenerate_tables(results: dict, output_dir: str, log: LogFn) -> dict:
    """Regenerate tables/*.tex from results.json (same code path the Writer used)."""
    from src.tables import table_contract, write_tables

    tables = write_tables(results, output_dir)
    names = [table.name for table in tables]
    contract: dict = {}
    try:
        contract = table_contract(tables)
    except Exception:  # noqa: BLE001 - the review evidence degrades, render does not
        contract = {}
    log(
        "Finalize (a): regenerated "
        + (", ".join(names) if names else "no tables")
    )
    return {
        "n": len(tables),
        "names": names,
        "paths": [table.path for table in tables],
        "contract": contract,
    }


# ---------------------------------------------------------------------------
# (b) references: verify inside the pipeline, rewrite the sentence
# ---------------------------------------------------------------------------


def _unwrap_input_table_wrappers(tex: str, log: LogFn) -> tuple[str, int]:
    """Remove Writer-made outer table floats around a generated input.

    The generated table files are COMPLETE table environments. A Writer that
    wraps one input in its own table float nests two floats and pdflatex fails
    with "Not in outer par mode" (three such errors blocked a whole dropout
    cell in the smoke gate). The outer wrapper also duplicates the caption and
    label. This deterministic pass replaces each such wrapper with the bare
    input line; the generated environment is the authoritative one.
    """
    pattern = re.compile(
        r"\\begin{table\*?}(?:\[[^\]]*\])?(?P<body>(?:(?!\\begin{table).)*?)"
        r"\\end{table\*?}",
        re.DOTALL,
    )
    unwrapped = 0
    out: list[str] = []
    cursor = 0
    tex = tex or ""
    for match in pattern.finditer(tex):
        body = match.group("body") or ""
        includes = re.findall(r"\\input{tables/[^}]+}", body)
        if len(includes) != 1:
            continue
        if "\\begin{tabular" in body or "\\begin{longtable" in body:
            continue
        out.append(tex[cursor:match.start()])
        out.append("\n" + includes[0] + "\n")
        cursor = match.end()
        unwrapped += 1
    if not unwrapped:
        return tex, 0
    out.append(tex[cursor:])
    log(
        "Finalize (a): unwrapped "
        + str(unwrapped)
        + " Writer-made table float(s) around generated complete table environments"
    )
    return "".join(out), unwrapped


def _citation_key_integrity(
    output_dir: str,
    rewrite_sentences: Optional[Callable[..., str]],
    log: LogFn,
    extra_bad_keys: Optional[dict[str, str]] = None,
) -> dict:
    """Every \\cite key must have a bibliography entry before the release compile.

    The Writer sometimes cites a key that is not in the run's references.bib
    (an invented or mis-keyed citation). The compile then carries an undefined
    citation, which the release policy treats as unresolved_reference and blocks
    the paper. Under the approved rule a bad citation is repaired by rewriting
    the sentence (up to two attempts) and then deleting the sentence and its
    claim -- never by leaving the token in place.
    """
    import re as _re

    tex_path = os.path.join(output_dir, "paper.tex")
    bib_path = os.path.join(output_dir, "references.bib")
    tex = _read_text(tex_path) or ""
    bib = _read_text(bib_path) or ""
    bib_keys = set(_re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    cite_pattern = _re.compile(
        r"\\(?:cite|citep|citet|parencite|textcite|autocite)\*?\{([^{}]*)\}"
    )
    cited: set[str] = set()
    for match in cite_pattern.finditer(tex):
        cited.update(key.strip() for key in match.group(1).split(",") if key.strip())
    missing = sorted(cited - bib_keys)
    extra = {
        str(key): str(reason)
        for key, reason in (extra_bad_keys or {}).items()
        if str(key).strip()
    }
    if extra:
        # A reference whose retrieved metadata has no author cannot be cited
        # honestly (F3: "Author, U." reached the released paper). The
        # bibliography builder keeps a placeholder; the citing sentences are
        # rewritten or deleted, and an uncited entry never prints.
        missing = sorted(set(missing) | (set(extra) & cited))
    record: dict[str, Any] = {
        "cited": len(cited),
        "bib_entries": len(bib_keys),
        "missing": missing,
        "rewritten": 0,
        "deleted": 0,
        "deferred": 0,
        "remaining": 0,
    }
    if not missing:
        return record
    try:
        from src.citations import _fix_reference_sentences
    except ImportError:
        record["remaining"] = len(missing)
        log(
            "Finalize (b2): unable to repair citations with no bibliography entry "
            "(citations module unavailable)"
        )
        return record
    bad_keys = {
        key: "cited in the manuscript but has no bibliography entry" for key in missing
    }
    for key, reason in extra.items():
        if key in bad_keys:
            bad_keys[key] = reason
    new_tex, rewritten, deleted, deferred = _fix_reference_sentences(
        tex, bad_keys, rewrite_sentences, log
    )
    if new_tex != tex:
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(new_tex)
    record["rewritten"] = len(rewritten)
    record["deleted"] = len(deleted)
    record["deferred"] = len(deferred)
    remaining: set[str] = set()
    for match in cite_pattern.finditer(new_tex):
        remaining.update(
            key.strip() for key in match.group(1).split(",") if key.strip()
        )
    record["remaining"] = len(remaining - bib_keys)
    log(
        "Finalize (b2): citation keys without bibliography entries: "
        + str(len(missing))
        + " (rewritten "
        + str(len(rewritten))
        + ", deleted "
        + str(len(deleted))
        + ", deferred "
        + str(len(deferred))
        + ", remaining "
        + str(record["remaining"])
        + ")"
    )
    return record


def _strip_missing_figures(tex: str, output_dir: str, log: LogFn) -> tuple[str, int]:
    """Remove figure environments whose image file does not exist.

    A Writer that embeds a figure it invented (or a filename that differs from
    the generated PNG) makes pdflatex fail with "File ... not found", and the
    paper cannot be released for a missing file that no analysis produced.
    The environment, its caption and the sentences that reference its label are
    removed and recorded; the rest of the paper is untouched.
    """
    import re as _re

    env_pattern = _re.compile(
        r"\\begin\{figure\*?\}(?:\[[^\]]*\])?(?P<body>.*?)"
        r"\\end\{figure\*?\}",
        _re.DOTALL,
    )
    graph_pattern = _re.compile(
        r"\\includegraphics(?:\[[^\]]*\])?\s*\{\s*([^{}]+?)\s*\}"
    )
    removed = 0
    for match in list(env_pattern.finditer(tex)):
        body = match.group("body") or ""
        files = [name.strip().strip('"') for name in graph_pattern.findall(body)]
        if not files:
            continue
        missing = [name for name in files if not os.path.exists(os.path.join(output_dir, name))]
        if not missing:
            continue
        env_text = match.group(0)
        labels = _re.findall(r"\\label\{(fig:[^{}]+)\}", env_text)
        tex = tex[: match.start()] + tex[match.end():]
        for label in labels:
            pattern = _re.compile(
                r"\\ref\s*\{" + _re.escape(label) + r"\}"
            )
            guard = 0
            while guard < 20:
                guard += 1
                hit = pattern.search(tex)
                if hit is None:
                    break
                start = tex.rfind(".", 0, hit.start())
                start = 0 if start < 0 else start + 1
                end = tex.find(".", hit.end())
                end = len(tex) if end < 0 else end + 1
                tex = tex[:start] + tex[end:]
        removed += 1
        log(
            "Finalize (a2): removed a figure environment whose file is missing ("
            + ", ".join(missing)
            + ")"
        )
    # A bare \includegraphics outside a figure environment.
    for match in list(graph_pattern.finditer(tex)):
        name = match.group(1).strip().strip('"')
        if os.path.exists(os.path.join(output_dir, name)):
            continue
        tex = tex[: match.start()] + tex[match.end():]
        removed += 1
        log("Finalize (a2): removed a missing-image include (" + name + ")")
    return tex, removed


def _regenerate_figure_captions(tex: str, output_dir: str, log: LogFn) -> tuple[str, int]:
    """Replace each figure caption with the caption computed from its sidecar.

    The figure contract is the source of truth: the Writer is given the caption
    generated from the Analyst's recorded metadata and told to use it verbatim,
    but it rewrites captions anyway ("the best model", or another model's
    name), which is exactly the F10/F11 defect the owner found. Making the
    caption deterministic removes that class at the source instead of blocking
    the release.
    """
    import re as _re

    try:
        from src.figure_contract import read_sidecars

        sidecars = read_sidecars(output_dir)
    except Exception:  # noqa: BLE001 - no sidecars means nothing to regenerate
        return tex, 0
    captions = {}
    for sidecar in sidecars or []:
        if not isinstance(sidecar, dict):
            continue
        caption = sidecar.get("caption")
        file = str(sidecar.get("file") or "")
        if file and isinstance(caption, str) and caption.strip():
            captions[file] = caption.strip()
    if not captions:
        return tex, 0
    env_pattern = _re.compile(
        r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", _re.DOTALL
    )
    graph = _re.compile(
        r"\\includegraphics(?:\[[^\]]*\])?\s*\{\s*([^{}]+?)\s*\}"
    )
    caption_re = _re.compile(r"\\caption\{", _re.DOTALL)
    changed = 0
    for match in list(env_pattern.finditer(tex)):
        env = match.group(0)
        files = [name.strip().strip('"') for name in graph.findall(env)]
        target = next((captions[name] for name in files if name in captions), None)
        if target is None:
            continue
        caption_match = caption_re.search(env)
        if caption_match is None:
            continue
        start = caption_match.end()
        depth = 1
        i = start
        while i < len(env) and depth:
            if env[i] == "{" and env[i - 1] != "\\":
                depth += 1
            elif env[i] == "}" and env[i - 1] != "\\":
                depth -= 1
            i += 1
        if depth:
            continue
        new_env = env[:start] + target + env[i - 1:]
        if new_env == env:
            continue
        tex = tex[: match.start()] + new_env + tex[match.end():]
        changed += 1
    if changed:
        log(
            "Finalize (a3): regenerated "
            + str(changed)
            + " figure caption(s) from the figure sidecars"
        )
    return tex, changed


def _clear_stale_bibliography_state(output_dir: str, log: LogFn) -> int:
    """Remove pdflatex/biber state that predates the final source.

    Finalize regenerates references.bib and rewrites sentences, but the
    Writer-stage .aux/.bcf/.bbl still describe the OLD citation set. A single
    compile then reports citations as undefined (and invariants can read a
    dangling key that is no longer in paper.tex at all). Clearing the state
    makes the release compile build its own auxiliary files from the final
    source.
    """
    removed = 0
    for name in (
        "paper.aux",
        "paper.bcf",
        "paper.bbl",
        "paper.blg",
        "paper.run.xml",
        "paper.out",
        "paper.toc",
    ):
        path = os.path.join(output_dir, name)
        try:
            if os.path.exists(path):
                os.remove(path)
                removed += 1
        except OSError:
            continue
    if removed:
        log(
            "Finalize (d): cleared "
            + str(removed)
            + " stale pdflatex/biber state file(s) before the release compile"
        )
    return removed


#: Batch 51.1: a \val{...} argument is masked before the naming step's name
#: test, since a model name inside a key is not one the reader sees. The
#: group is the key (read once more when the two best models differ).
_NAMING_VAL_ARGUMENT_RE = re.compile(r"\\val\s*\{([^{}]*)\}")
#: The abstract command whose braced text the naming step splits by sentence.
_NAMING_ABSTRACT_RE = re.compile(r"\\abstract\s*\{")
#: A phrase followed by one of these words is about a model class or family.
_NAMING_CLASS_FOLLOWS_RE = re.compile(r"\s+(?:class|family)\b", re.IGNORECASE)

#: The units a phrase is tested in, as finalize.json records them.
NAMING_UNIT_BODY = "body sentence"
NAMING_UNIT_ABSTRACT = "abstract sentence"
NAMING_UNIT_PREAMBLE = "preamble, outside the abstract"


def _naming_abstract_spans(masked: str) -> list[tuple[int, int]]:
    """The offsets of each \\abstract{...} command's own text, end by brace balance.

    *masked* is the manuscript with its comments blanked (offsets kept). The
    abstract holds \\val{...} braces, so its end is the brace that closes the
    one after \\abstract, not the first closing brace. An unbalanced abstract
    gives no span.
    """
    spans: list[tuple[int, int]] = []
    for match in _NAMING_ABSTRACT_RE.finditer(masked):
        start = match.end()
        depth = 1
        index = start
        while index < len(masked):
            char = masked[index]
            if char == "\\":
                index += 2
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    spans.append((start, index))
                    break
            index += 1
    return spans


def _name_the_best_model(
    tex: str,
    results: dict,
    log: LogFn,
    *,
    skipped: Optional[list] = None,
) -> tuple[str, int]:
    """Replace bare "the best model" prose with the model's actual name.

    The owner's F10: "the best model" referred to two different models because
    the phrase never carried a name. Captions are regenerated from the
    sidecars, but the prose can still say "the best model". Naming it
    deterministically from results.best_model removes the ambiguity without an
    LLM call and satisfies the F10 contract everywhere in the text.

    Batch 51.1 (2026-11-21; class A), three parts of one defect shown on the
    recorded runs (the step replaced 18 phrases in 10 runs: 4 phrases in 3 runs
    named the wrong model, one of them a cited study's "best model"; four
    repeated or contradicted the model their own sentence names, one of them
    also wrong; two sentence-initial "The best model" lost their capital):

    - The name is results.best_model; results.best_single_model only when
      best_model is unset. The code read best_single_model first, against this
      docstring and the Writer contract (src/writer_contract.py: the best single
      model "is NOT the best model").
    - A phrase is replaced only in a sentence that names neither
      results.best_model nor results.best_single_model and holds no citation
      command (the linter's _CITE_CMD). The names are matched by
      src.figure_contract.model_variants and the display label, case-
      insensitively, after every \\val{...} argument is masked. When the two
      models differ, a phrase followed by "class" or "family" is left too: round
      108's sensitivity refit is of the best single model's class
      (src/analysis_helpers.py); and so is a phrase whose sentence reads a
      \\val{...} key of the best single model (its name by model_variants in the
      key, or a key path holding "best_single_model"): "the best model reached
      an AUC of \\val{results.all_models.XGBoost.auc}" prints XGBoost's number,
      and naming the ensemble there would put it under the wrong name (the
      batch's diff review, must 1). This is the Writer contract's own line
      (unnamed_best_model_findings): a sentence that names the best model
      already passes its check, and one that calls the best single model "the
      best model" is a finding for the Writer, not a name for the step to add;
      a sentence that names only a comparison model is still named.
    - A capital "The best model" keeps its capital.

    The sentence is the pipeline's own (src.citations.sentence_spans) in the
    document body, read as the splitter reads it (comments blanked, and the
    preamble blanked, so the body's first sentence does not carry the
    abstract). A phrase in the abstract (\\abstract{...}, which the recorded
    papers put before \\begin{document}, where the splitter masks the text) is
    tested within the abstract's own text, split by sentence; the abstract's
    end is found by brace balance, since it holds \\val{...} braces. A phrase
    elsewhere in the preamble is left as written (none on record).

    *skipped*, when given a list, receives one record per phrase left as
    written: the phrase, its line and offset in *tex*, the unit it was tested
    in, the reason and the sentence. The reason names the key the name was
    read from (results.best_single_model when best_model is unset). Known
    limits: a model written in other words ("gradient-boosted" for XGBoost,
    "the stacked ensemble") or in the plural ("random forests") is not seen by
    the name test; a label inside \\ref{...} ("fig:roc_xgboost") is read as a
    name though the reader sees only "Figure 3", so the phrase is left bare; a
    sentence about this run's best model that also cites a study is left bare;
    and where the Writer itself mislabels a model (round 109's "refitted the
    stacking ensemble (best model)" for a refit of the best single model) the
    step cannot see it.
    """
    import re as _re

    from src.citations import _mask_comments, analyzed_tex, sentence_spans
    from src.figure_contract import _FALLBACK_MODEL_NAMES, model_variants
    from src.manuscript_linter import _CITE_CMD

    best = ""
    best_key = ""
    single = ""
    if isinstance(results, dict):
        for key in ("best_model", "best_single_model"):
            value = results.get(key)
            if isinstance(value, str) and value.strip():
                best = value.strip()
                best_key = "results." + key
                break
        value = results.get("best_single_model")
        if isinstance(value, str) and value.strip():
            single = value.strip()
    if not best:
        return tex, 0
    pattern = _re.compile(
        r"\bthe\s+(?:best(?:-performing)?|best-performing)\s+model\b",
        _re.IGNORECASE,
    )
    if not pattern.search(tex or ""):
        return tex, 0
    text = tex
    differ = bool(single) and single != best
    named: list[tuple[str, str]] = [(best_key, best)]
    if differ:
        named.append(("results.best_single_model", single))
    name_patterns: list[tuple[str, str, list[Any]]] = []
    for key, name in named:
        variants = set(model_variants(name))
        display = _FALLBACK_MODEL_NAMES.get(name)
        if display:
            variants.add(display)
        name_patterns.append(
            (
                key,
                name,
                [
                    _re.compile(
                        r"(?<![A-Za-z])" + _re.escape(variant) + r"(?![A-Za-z])",
                        _re.IGNORECASE,
                    )
                    for variant in sorted(variants)
                ],
            )
        )
    # The tests read each sentence as the splitter does: comments blanked and,
    # in the body, the preamble blanked (so the body's first sentence does not
    # carry the abstract); offsets match *text*.
    masked = _mask_comments(text)
    analyzed = analyzed_tex(text)
    body_at = masked.find("\\begin{document}")
    abstracts = _naming_abstract_spans(masked)
    body_spans = sentence_spans(text)
    abstract_spans: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def _unit_of(position: int) -> tuple[str, str]:
        for start, end in abstracts:
            if start <= position < end:
                if (start, end) not in abstract_spans:
                    abstract_spans[(start, end)] = [
                        (start + s, start + e) for s, e in sentence_spans(text[start:end])
                    ]
                for s, e in abstract_spans[(start, end)]:
                    if s <= position < e:
                        return NAMING_UNIT_ABSTRACT, masked[s:e]
                return NAMING_UNIT_ABSTRACT, masked[start:end]
        if 0 <= body_at and position < body_at:
            return NAMING_UNIT_PREAMBLE, ""
        for s, e in body_spans:
            if s <= position < e:
                return NAMING_UNIT_BODY, analyzed[s:e]
        return NAMING_UNIT_BODY, analyzed

    def _skip_reason(match: Any, unit: str, sentence: str) -> str:
        if unit == NAMING_UNIT_PREAMBLE:
            return "in the preamble, outside the abstract"
        if _CITE_CMD.search(sentence):
            return "the sentence holds a citation command"
        val_keys: list[str] = []

        def _masked_key(found: Any) -> str:
            val_keys.append(found.group(1))
            return " 0 "

        seen = _NAMING_VAL_ARGUMENT_RE.sub(_masked_key, sentence)
        for key, name, patterns in name_patterns:
            if any(p.search(seen) for p in patterns):
                return "the sentence names " + key + " (" + name + ")"
        if differ:
            single_patterns = name_patterns[-1][2]
            for val_key in val_keys:
                if "best_single_model" in val_key or any(p.search(val_key) for p in single_patterns):
                    return (
                        "the sentence reads a \\val key of results.best_single_model ("
                        + single
                        + "): "
                        + val_key
                    )
        if differ and _NAMING_CLASS_FOLLOWS_RE.match(text, match.end()):
            return (
                "a model class or family phrase, and results.best_model ("
                + best
                + ") is not results.best_single_model ("
                + single
                + ")"
            )
        return ""

    pieces: list[str] = []
    last = 0
    count = 0
    left: list[dict[str, Any]] = []
    for match in pattern.finditer(text):
        unit, sentence = _unit_of(match.start())
        reason = _skip_reason(match, unit, sentence)
        if reason:
            left.append(
                {
                    "phrase": match.group(0),
                    "line": text.count("\n", 0, match.start()) + 1,
                    "offset": match.start(),
                    "unit": unit,
                    "reason": reason,
                    "sentence": " ".join(sentence.split())[:300],
                }
            )
            continue
        article = "The" if match.group(0)[:1].isupper() else "the"
        pieces.append(text[last : match.start()])
        pieces.append(article + " " + best + " (best model)")
        last = match.end()
        count += 1
    pieces.append(text[last:])
    new_tex = "".join(pieces) if count else tex
    if count:
        log(
            'Finalize (a4): named the best model ("' + best + '") in '
            + str(count)
            + " prose phrase(s)"
        )
    if left:
        log(
            "Finalize (a4): left "
            + str(len(left))
            + ' "the best model" phrase(s) as written; finalize.json '
            "best_model_naming_skipped gives each with its reason"
        )
    if skipped is not None:
        skipped.extend(left)
    return new_tex, count


def _clean_llm_rewrite(response: Any) -> str:
    """Model output -> one plain line, fences and surrounding quotes removed."""
    cleaned = str(response or "").strip()
    fence = chr(96) * 3
    cleaned = re.sub(r"^" + fence + r"(?:latex|tex|json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*" + fence + r"$", "", cleaned).strip()
    return cleaned.strip('"').strip()


def _make_rewrite_sentences(
    ctx: Any, config: dict, log: LogFn
) -> Optional[Callable[..., str]]:
    """A Writer-backed sentence rewriter for the citation and number rules.

    The rewriter is an LLM call through the existing Writer agent
    (BaseAgent.call_llm). It is built lazily, on the first sentence that
    actually needs rewriting, so a run with a clean bibliography and clean
    prose never pays for it, and a test that fakes the reference hook never
    needs an API key.

    The citation keys the caller passes are the ONLY keys in the prompt:
    nothing about a particular run's bibliography is hardcoded here.
    """
    state: dict[str, Any] = {"writer": None, "failed": False}

    def _writer() -> Any:
        """Instantiate the Writer once; return None if it cannot be built."""
        if state["failed"]:
            return None
        if state["writer"] is None:
            try:
                from src.agents.writer import Writer

                state["writer"] = Writer(ctx, "writer", config)
            except Exception as exc:  # noqa: BLE001 - rewrite is best effort
                state["failed"] = True
                log(
                    "Finalize (b): Writer rewrite callable unavailable ("
                    + type(exc).__name__
                    + ": "
                    + str(exc)
                    + "); sentences will be handled by the calling rule"
                )
                return None
        return state["writer"]

    def rewrite_sentences(
        sentence: str,
        bad_keys: Optional[Sequence[str]] = None,
        **_kwargs: Any,
    ) -> str:
        """Rewrite one sentence without the unverifiable reference(s).

        Returns the rewritten sentence, or an empty string when no rewrite
        is possible: the caller's approved rule then deletes the sentence
        and its claim rather than deleting only the citation token.
        """
        writer = _writer()
        if writer is None:
            return ""
        text = (sentence or "").strip()
        if not text:
            return ""
        keys = [str(key) for key in (bad_keys or []) if str(key).strip()]
        state["attempts"] = int(_finalize_config(config).get("rewrite_attempts", 2) or 2)
        citation = (
            " It currently cites reference key(s) that verification could not "
            "find: " + ", ".join(keys) + "."
            if keys
            else " It currently states a number that no results key supports."
        )
        from src.rewrite_contract import (  # noqa: PLC0415 - optional module
            JUDGE_PROMPT,
            rewrite_with_contract,
            unmask,
        )

        def masked_call(masked: str) -> str:
            """Model call on the MASKED sentence (section 2.4 lock tokens)."""
            masked_prompt = (
                "Rewrite the sentence below so it makes the same point without "
                "the questionable citation or unsupported number." + citation + "\n"
                "Rules: keep every placeholder of the form U+27E6nU+27E7 "
                "EXACTLY as written -- those are locked numbers, citations and "
                "LaTeX tokens and may not be changed, added or removed; keep "
                "the words around them in the same tense and voice; return "
                "ONLY the rewritten sentence on one line. If the sentence "
                "cannot survive without the questionable citation or number, "
                "return the single word DELETE.\n\nSENTENCE:\n" + masked
            )
            return _clean_llm_rewrite(writer.call_llm(masked_prompt, max_tokens=800))

        def equivalence_judge(original: str, rewritten: str) -> str:
            judge_prompt = JUDGE_PROMPT.replace(
                "<<<ORIGINAL>>>", original
            ).replace("<<<REWRITTEN>>>", rewritten)
            return writer.call_llm(
                judge_prompt, max_tokens=800, temperature_override=0
            )

        contract = rewrite_with_contract(
            text,
            llm_call=masked_call,
            judge_call=equivalence_judge,
            max_attempts=max(1, int(state.get("attempts", 2))),
            mode="sentence",
            kind="sentence",
            where=", ".join(keys),
            log_path=os.path.join(str(getattr(ctx, "output_dir", "") or ""), "rewrites.json"),
            # The citation rule's whole purpose is removing the bad citation
            # token, so a dropped citation placeholder is the rule's input
            # change, not model freedom (section 2.4 covers every other lock).
            allow_multiset_change=bool(keys),
        )
        if not contract.get("accepted"):
            log(
                "Finalize (b): sentence rewrite rejected by the rewrite "
                "contract: " + "; ".join(contract.get("rejection_reasons") or [])
            )
            return ""
        cleaned = unmask(contract.get("text") or "", contract.get("mapping") or {}).strip()
        if not cleaned or cleaned.upper().startswith("DELETE"):
            return ""
        # A rewrite is spliced into paper.tex. Reject candidates that could
        # break the document (unbalanced braces, an unescaped % that would
        # swallow the sentence's closing brace, unbalanced math); the caller's
        # rule then retries and deletes the sentence instead of shipping a
        # broken PDF. This class of defect failed a dropout cell in the smoke
        # gate at "Not in outer par mode" after a rewrite.
        if (
            not _latex_safe_sentence(cleaned)
            or cleaned.count("$") % 2 != (text or "").count("$") % 2
        ):
            log(
                "Finalize (b): rewrite rejected as LaTeX-unsafe; the sentence "
                "is left for the rewrite-then-delete rule"
            )
            return text
        return cleaned

    def unavailable() -> bool:
        """True when the rewrite callable itself could not be built/called."""
        return bool(state["failed"])

    rewrite_sentences.unavailable = unavailable  # type: ignore[attr-defined]
    return rewrite_sentences


def _normalise_reference_report(report: Any, run_dir: str, config: dict) -> dict:
    """Turn any supported verification report shape into one release shape.

    The citations track owns the report; this accepts its dict, a bare list
    of resolutions, and the pre-existing verify_references summary, so
    finalize does not depend on one serialisation detail.
    """
    finalize_cfg = _finalize_config(config)
    min_share = float(
        finalize_cfg.get("min_verified_share", DEFAULT_MIN_VERIFIED_SHARE)
    )
    if isinstance(report, dict) and isinstance(report.get("min_share"), (int, float)):
        # The citations track owns its own threshold; honor the report's
        # value so two thresholds can never disagree silently.
        min_share = float(report["min_share"])
    counts: dict = {}
    resolutions: list = []
    source_report: dict = {}
    if isinstance(report, dict):
        source_report = report
        counts = report.get("counts") or {}
        resolutions = report.get("resolutions") or []
    elif isinstance(report, list):
        resolutions = report
    statuses = [
        str(item.get("status", ""))
        for item in resolutions
        if isinstance(item, dict)
    ]
    verified = _safe_int(
        source_report.get("verified"),
        _safe_int(counts.get("resolved"), statuses.count("resolved")),
    )
    not_found = _safe_int(
        source_report.get("not_found"),
        _safe_int(counts.get("not_found"), statuses.count("not_found")),
    )
    unresolved = _safe_int(
        source_report.get("unresolved"),
        _safe_int(counts.get("unresolved"), statuses.count("unresolved")),
    )
    n = _safe_int(source_report.get("n"), len(resolutions))
    if not n:
        n = verified + not_found + unresolved
    # The release signal uses the POST-FIX share: a reference that the fix
    # rule removed must not count against the released bibliography.
    share = source_report.get("verified_share_after")
    if not isinstance(share, (int, float)):
        share = source_report.get("verified_share")
    if not isinstance(share, (int, float)):
        share = (verified / n) if n else 1.0
    share = float(share)
    share_before = source_report.get("verified_share_before")
    report_path = source_report.get("report_path") or os.path.join(
        run_dir, "references_verification.json"
    )
    bad_keys_remaining = source_report.get("bad_keys_remaining") or []
    validator_ok = source_report.get("validator_ok")
    # The citations track owns the verdict; ok means no bad reference is still
    # cited, the post-fix share clears its minimum, and no forbidden key is
    # left. Fall back to the observation if the report predates the flag.
    if isinstance(source_report.get("ok"), bool):
        fail_closed = not bool(source_report["ok"])
    else:
        fail_closed = bool(not_found) or (n > 0 and share < min_share)
    if bad_keys_remaining:
        fail_closed = True
    # validator_ok also covers prose-level citation validator findings
    # (e.g. sentence_starts_lowercase after a citation token). Those are not
    # "a reference does not exist": the owner's reference_not_verified fact is
    # about verification. Only citation-integrity validator findings stay
    # fail-closed here; prose findings are recorded as advisory below.
    if validator_ok is False:
        validation_findings = source_report.get("validation_findings") or []
        integrity_codes = ("citation", "dangling", "unknown_key", "malformed", "missing_reference")
        if any(
            any(str(finding.get("code") or "").startswith(code) for code in integrity_codes)
            for finding in validation_findings
            if isinstance(finding, dict)
        ):
            fail_closed = True
    deleted_sentences = source_report.get("deleted_sentences") or []
    return {
        "ran": True,
        "error": None,
        "ok": source_report.get("ok"),
        "verified": verified,
        "not_found": not_found,
        "unresolved": unresolved,
        "unresolved_transient": _safe_int(
            source_report.get("unresolved_transient")
        ),
        "n": n,
        "verified_share": round(share, 4),
        "verified_share_before": (
            round(float(share_before), 4)
            if isinstance(share_before, (int, float))
            else None
        ),
        "min_verified_share": min_share,
        "below_target": source_report.get("below_target"),
        "placeholder_authors": source_report.get("placeholder_authors") or [],
        "bad_keys_remaining": list(bad_keys_remaining),
        "validator_ok": validator_ok,
        "rewritten": _safe_int(
            source_report.get("rewritten"),
            _safe_int(source_report.get("sentences_rewritten")),
        ),
        "deleted": _safe_int(
            source_report.get("deleted"),
            _safe_int(source_report.get("sentences_deleted")),
        ),
        "deleted_sentences": [
            item for item in deleted_sentences if isinstance(item, dict)
        ],
        "report_path": report_path,
        "fail_closed": fail_closed,
        "source": "citations.verify_and_fix_references",
    }


def _reference_not_run(error: str) -> dict:
    """The not-run shape: an unverified bibliography is not a clean one."""
    return {
        "ran": False,
        "error": error,
        "verified": 0,
        "not_found": 0,
        "unresolved": 0,
        "n": 0,
        "verified_share": 0.0,
        "rewritten": 0,
        "deleted": 0,
        "report_path": None,
        "fail_closed": True,
        "source": "not-run",
    }


def _verify_references(
    run_dir: str,
    config: dict,
    rewrite_sentences: Optional[Callable[..., str]],
    log: LogFn,
) -> dict:
    """Run the citations track's verify-and-fix rule inside the pipeline.

    Defensive by design: until the citations track lands, the module may not
    expose the function yet. A missing function is reported as not-run (the
    release decision treats an unverified bibliography as fail-closed), never
    as a crash.
    """
    # The citations track owns the rule; its module may be src.citations or
    # a facade re-exported from src.reference_resolver. Accept either, and
    # treat "not implemented yet" as not-run rather than as a crash.
    verify_and_fix_references = None
    for module_name in ("src.citations", "src.reference_resolver"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        candidate = getattr(module, "verify_and_fix_references", None)
        if callable(candidate):
            verify_and_fix_references = candidate
            break
    if verify_and_fix_references is not None:
        try:
            report = verify_and_fix_references(run_dir, config, rewrite_sentences, log)
        except TypeError:
            # Signature drift: retry with keyword names.
            try:
                report = verify_and_fix_references(
                    run_dir=run_dir,
                    config=config,
                    rewrite_sentences=rewrite_sentences,
                    log=log,
                )
            except Exception as exc:  # noqa: BLE001 - reported, fail-closed
                log("Finalize (b): reference verification failed: " + str(exc))
                return _reference_not_run(type(exc).__name__ + ": " + str(exc))
        except Exception as exc:  # noqa: BLE001 - reported, fail-closed
            log("Finalize (b): reference verification failed: " + str(exc))
            return _reference_not_run(type(exc).__name__ + ": " + str(exc))
        try:
            normalised = _normalise_reference_report(report, run_dir, config)
        except Exception as exc:  # noqa: BLE001 - an unreadable report is not-run
            log("Finalize (b): reference report unreadable: " + str(exc))
            return _reference_not_run("reference report unreadable: " + str(exc))
        normalised["source"] = "citations.verify_and_fix_references"
        log(
            "Finalize (b): reference verification: "
            + str(normalised["verified"])
            + " verified, "
            + str(normalised["not_found"])
            + " not found, "
            + str(normalised["unresolved"])
            + " unresolved ("
            + str(normalised["rewritten"])
            + " sentence(s) rewritten, "
            + str(normalised["deleted"])
            + " deleted)"
        )
        return normalised

    # Fallback: deterministic verification only (no sentence rewrite). This
    # keeps the reference signal meaningful while the citations track's
    # rewrite path is being built, and never claims a paper is verified.
    try:
        from src.reference_resolver import (
            default_transport,
            parse_bibtex,
            verify_references,
        )
    except ImportError as exc:
        log("Finalize (b): reference verification not available: " + str(exc))
        return _reference_not_run("reference verification module unavailable: " + str(exc))
    bib_text = _read_text(os.path.join(run_dir, "references.bib"))
    if not bib_text:
        log("Finalize (b): no references.bib; nothing to verify")
        return {
            "ran": True,
            "error": None,
            "verified": 0,
            "not_found": 0,
            "unresolved": 0,
            "n": 0,
            "verified_share": 1.0,
            "rewritten": 0,
            "deleted": 0,
            "report_path": None,
            "fail_closed": False,
            "source": "no-bibliography",
        }
    try:
        references = parse_bibtex(bib_text)
        summary = verify_references(references, default_transport)
        report_path = os.path.join(run_dir, "references_verification.json")
        _write_json(report_path, summary)
        normalised = _normalise_reference_report(summary, run_dir, config)
        normalised["source"] = "reference_resolver.verify_references (fallback, no rewrite)"
        log(
            "Finalize (b): fallback reference verification (no sentence rewrite): "
            + str(normalised["verified"])
            + " verified, "
            + str(normalised["not_found"])
            + " not found, "
            + str(normalised["unresolved"])
            + " unresolved"
        )
        return normalised
    except Exception as exc:  # noqa: BLE001 - reported, fail-closed
        log("Finalize (b): fallback reference verification failed: " + str(exc))
        return _reference_not_run(type(exc).__name__ + ": " + str(exc))


# ---------------------------------------------------------------------------
# The prose-decimal rule (approved section 2.2, shared with the numbers track)
# ---------------------------------------------------------------------------

_PROSE_SENTENCE_BOUNDARY = re.compile(r"[.!?](?=\s|$)")


_HEADING_PREFIX = re.compile(
    r"\s*\\(?:section|subsection|subsubsection|paragraph|subparagraph)\*?\{[^{}\n]*\}\s*"
)


def _sentence_bounds(tex: str, start: int, end: int) -> Optional[tuple[str, int, int]]:
    """The sentence around one character span, or None when it is unsafe.

    Conservative on purpose: this rule deletes text when two rewrites fail,
    so a span that crosses a paragraph break, includes a LaTeX environment,
    or is too short/long to be a sentence is left alone rather than mangled.
    """
    if not (0 <= start < end <= len(tex)):
        return None
    window_start = max(0, start - 600)
    window_end = min(len(tex), end + 600)
    before = tex[window_start:start]
    after = tex[end:window_end]
    matches_before = list(_PROSE_SENTENCE_BOUNDARY.finditer(before))
    slice_start = window_start + (matches_before[-1].end() if matches_before else 0)
    match_after = _PROSE_SENTENCE_BOUNDARY.search(after)
    slice_end = end + (match_after.end() if match_after else len(after))
    # Clamp to the paragraph containing the span rather than refusing to edit
    # the last sentence before a paragraph break (\\end{document} is one).
    paragraph_start = tex.rfind("\n\n", window_start, start)
    if paragraph_start != -1:
        slice_start = max(slice_start, paragraph_start + 2)
    paragraph_end = tex.find("\n\n", end, slice_end + 2)
    if paragraph_end != -1:
        slice_end = min(slice_end, paragraph_end)
    # Phase 1j batch 36 (review of 2026-11-17, finding J): the first sentence
    # after a heading started at the heading, and the block-command test
    # below then refused it, so it was neither rewritten nor deleted. A
    # heading whose title holds no brace is stepped over; anything else is
    # refused as before.
    heading = _HEADING_PREFIX.match(tex, slice_start, slice_end)
    if heading is not None and heading.end() <= start:
        slice_start = heading.end()
    raw = tex[slice_start:slice_end]
    stripped = raw.strip()
    if not (10 <= len(stripped) <= 1500):
        return None
    # A span whose sentence boundary swallows a block command is not one
    # editable sentence: rewriting it would delete structure.
    if re.search(
        r"\\(?:begin|end|section|subsection|subsubsection|paragraph|"
        r"subparagraph|item|label|caption)\b",
        stripped,
    ):
        return None
    leading = len(raw) - len(raw.lstrip())
    trailing = len(raw) - len(raw.rstrip())
    return stripped, slice_start + leading, slice_end - trailing


def _finding_span(tex: str, finding: dict) -> Optional[tuple[int, int]]:
    """The character span a number-audit finding points at, if recoverable."""
    span = finding.get("span")
    start = end = None
    if isinstance(span, dict):
        start, end = span.get("start"), span.get("end")
    elif isinstance(span, (list, tuple)) and len(span) >= 2:
        start, end = span[0], span[1]
    else:
        start, end = finding.get("start"), finding.get("end")
    if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(tex):
        return start, end
    needle = finding.get("decimal") or finding.get("needle")
    if not isinstance(needle, str) or not needle or len(needle) > 20:
        return None
    index = tex.find(needle)
    if index < 0:
        return None
    return index, index + len(needle)


def _prose_decimal_findings(tex: str) -> Optional[list[dict]]:
    """The number audit's prose_unkeyed_decimal findings, or None if unavailable."""
    try:
        from src.number_audit import audit_tex
    except ImportError:
        return None
    findings = audit_tex(tex)
    if not isinstance(findings, list):
        return None
    return [
        finding
        for finding in findings
        if isinstance(finding, dict)
        and finding.get("code") == "prose_unkeyed_decimal"
    ]


def _protected_mask(tex: str) -> bytearray:
    r"""One byte per character: 1 inside a protected span (\\val, \cite, ...).

    Phase 1f H15: the prose-number rule deleted a sentence whose start fell
    inside a \val key ("...scalar.delta_rmsea} in RMSEA..."), because a period
    inside the key was treated as a sentence end. The released paper carried the
    fragment "6_invariance.BYSEX.steps.scalar.delta_rmsea}". Deletion and
    rewrite must never splice through a protected span.
    """
    try:
        from src.number_audit import _protected_mask as _mask

        return _mask(tex)
    except Exception:  # noqa: BLE001 - a mask failure must not lose the rule
        return bytearray(len(tex or ""))


def _sentence_boundary_unsafe(tex: str, mask: bytearray, start: int, end: int) -> bool:
    """True when deleting/rewriting [start, end) would cut a protected span."""
    if start < 0 or end > len(tex) or start >= end:
        return True
    if start < len(mask) and mask[start]:
        return True
    if end > 0 and end - 1 < len(mask) and mask[end - 1]:
        return True
    if tex[start] in "}" or tex[end - 1] in "{":
        return True
    fragment = tex[start:end]
    return fragment.count("{") != fragment.count("}")


def _apply_prose_decimal_rule_legacy(
    tex: str,
    output_dir: str,
    config: dict,
    rewrite_sentences: Optional[Callable[..., str]],
    log: LogFn,
) -> tuple[str, dict]:
    """Before batch 36 (kept for callers with the sentence rewriter only).

    Section 2.2: an unkeyed prose decimal is rewritten, then its sentence deleted.

    Up to rewrite_attempts targeted rewrites through the Writer callable;
    whatever is still unkeyed is deleted with the claim it carried, and the
    deletion is logged and recorded. This is the shared rule the numbers
    track exposes prose_decimal_spans for; finalize owns the text surgery
    because it owns the render that follows.
    """
    finalize_cfg = _finalize_config(config)
    result: dict[str, Any] = {
        "ran": False,
        "rewritten": 0,
        "deleted": 0,
        "unchanged_rewrites": 0,
        "remaining": None,
        "deleted_sentences": [],
        "error": None,
    }
    findings = _prose_decimal_findings(tex)
    if findings is None:
        result["error"] = "number_audit.audit_tex unavailable"
        return tex, result
    result["ran"] = True
    if rewrite_sentences is None:
        result["error"] = "no Writer rewrite callable available"
        return tex, result
    attempts = _safe_int(finalize_cfg.get("rewrite_attempts"), DEFAULT_REWRITE_ATTEMPTS)
    attempts = attempts if attempts > 0 else DEFAULT_REWRITE_ATTEMPTS
    max_edits = _safe_int(finalize_cfg.get("max_prose_edits"), 40)
    for _round in range(attempts):
        target = _prose_decimal_findings(tex) or []
        if not target:
            break
        rewritten_this_round = 0
        for finding in target:
            span = _finding_span(tex, finding)
            if span is None:
                continue
            bounds = _sentence_bounds(tex, span[0], span[1])
            if bounds is None:
                continue
            sentence, start, end = bounds
            if _sentence_boundary_unsafe(
                tex, _protected_mask(tex), start, end
            ):
                result["skipped_protected"] = (
                    result.get("skipped_protected", 0) + 1
                )
                log(
                    "Finalize (b): refused to rewrite a sentence whose span "
                    "cuts a protected \\val/\\cite span"
                )
                continue
            replacement = rewrite_sentences(sentence, [])
            if not replacement:
                continue
            if str(replacement) == sentence:
                # Phase 1i round-1 fix: a callable that returns the sentence
                # unchanged has not rewritten it. Counting that as a change
                # made the transform chain report "2 change(s) but wrote
                # identical bytes" (round-1 psy_els_mathse_calibration blocked
                # with transform_not_applied). A no-op is a failed rewrite: it
                # is recorded, not counted, and the loop moves on to the next
                # finding; the approved rewrite-then-delete rule then decides
                # what remains after the attempts.
                result["unchanged_rewrites"] += 1
                continue
            tex = tex[:start] + replacement + tex[end:]
            result["rewritten"] += 1
            rewritten_this_round += 1
            if result["rewritten"] >= max_edits:
                break
            # Offsets moved; re-audit before touching another sentence.
            break
        if not rewritten_this_round or result["rewritten"] >= max_edits:
            break
    remaining = _prose_decimal_findings(tex) or []
    if remaining and getattr(rewrite_sentences, "unavailable", lambda: False)():
        # The approved rule deletes after two failed REWRITES. A rewrite
        # infrastructure that cannot be built at all is not two failed
        # rewrites, and deleting claims on that basis would be dishonest.
        result["error"] = (
            "sentence rewrite callable unavailable; prose-decimal deletion "
            "rule not applied"
        )
        result["remaining"] = len(remaining)
        return tex, result
    # Phase 1f H15: delete one sentence at a time and re-audit after every
    # splice. The old loop held spans computed before its own edits, and a
    # period inside a \val key made a sentence start mid-macro, so the splice
    # cut a protected span. A span that would cut one is now refused and
    # recorded (the check battery still reports the unsupported number).
    attempted = 0
    while attempted < max_edits:
        current = _prose_decimal_findings(tex) or []
        if not current:
            break
        finding = current[0]
        attempted += 1
        span = _finding_span(tex, finding)
        if span is None:
            break
        bounds = _sentence_bounds(tex, span[0], span[1])
        if bounds is None:
            break
        sentence, start, end = bounds
        if _sentence_boundary_unsafe(tex, _protected_mask(tex), start, end):
            result["skipped_protected"] = result.get("skipped_protected", 0) + 1
            log(
                "Finalize (b): refused to delete a sentence whose span cuts a "
                "protected \\val/\\cite span; the number audit reports it"
            )
            # Stop rather than loop on the same finding: the check battery owns
            # what remains, and a second pass would attempt the same splice.
            break
        tex = tex[:start] + tex[end:]
        result["deleted"] += 1
        result["deleted_sentences"].append(
            {
                "section": "prose",
                "reason": "prose_unkeyed_decimal",
                "sentence": sentence[:400],
                "detail": finding.get("detail") or finding.get("snippet") or "",
            }
        )
        log(
            "Finalize (b): deleted a sentence that still stated an unsupported "
            "number after rewrites: " + sentence[:140]
        )
    leftover = _prose_decimal_findings(tex) or []
    result["remaining"] = len(leftover)
    if tex != _read_text(os.path.join(output_dir, "paper.tex")):
        with open(os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8") as fh:
            fh.write(tex)
        log(
            "Finalize (b): prose-number rule rewrote "
            + str(result["rewritten"])
            + " and deleted "
            + str(result["deleted"])
            + " sentence(s)"
        )
    return tex, result


# ---------------------------------------------------------------------------
# (c) deterministic checks over the pipeline's own artifacts
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Phase 1j batch 36: the number rule, built to its reviewed design
# (docs/number_rule_design.md; reviews/n29/fresh_review_number_rule.md).
# ---------------------------------------------------------------------------

#: Model calls the number rule may make in one run (the Writer's choices and
#: the equivalence judge together). Review of 2026-11-17, finding L item 8.
NUMBER_RULE_MAX_CALLS = 20

#: Environments whose text the host builds (notes, captions): a hand-typed
#: number there is the host's own defect, recorded, never sent and never
#: deleted (review finding J).
_HOST_TEXT_ENVIRONMENTS = (
    "table", "table*", "figure", "figure*", "threeparttable", "tablenotes",
    "longtable", "minipage",
)

_QUESTION_LABEL = re.compile(
    r"^\s*(?:\\noindent\s*)?(?:\\(?:textbf|emph|textit)\{\s*)?(?:RQ\s*\d+|H\s*\d+[a-z]?|"
    r"Research question\s*\d+|Hypothesis\s*\d+)\b",
    re.I,
)
#: A hypothesis named in brackets anywhere in the sentence ("... (H1).").
_QUESTION_TAG = re.compile(r"\((?:RQ\s*\d+|H\s*\d+[a-z]?)\)", re.I)
#: A heading command that ends right before a sentence, and its title.
_HEADING_BEFORE = re.compile(
    r"\\(?:section|subsection|subsubsection|paragraph|subparagraph)\*?\{([^{}\n]*)\}\s*$"
)


def _inside_host_text(tex: str, position: int) -> bool:
    """True when ``position`` lies inside a float, a note or a caption."""
    stack: list[str] = []
    for match in re.finditer(r"\\(begin|end)\{([A-Za-z*]+)\}", tex[:position]):
        if match.group(1) == "begin":
            stack.append(match.group(2))
        elif match.group(2) in stack:
            while stack and stack.pop() != match.group(2):
                pass
    if any(name in _HOST_TEXT_ENVIRONMENTS for name in stack):
        return True
    caption = tex.rfind("\\caption", 0, position)
    if caption >= 0:
        depth = 0
        opened = False
        for character in tex[caption:position]:
            if character == "{":
                depth += 1
                opened = True
            elif character == "}":
                depth -= 1
        if opened and depth > 0:
            return True
    return False


def _is_question_or_hypothesis(sentence: str, tex: str = "", start: int = -1) -> bool:
    """A research question or a hypothesis: never deleted by this rule.

    With ``tex`` and ``start``, a heading that ends right before the sentence
    and names a research question or hypothesis counts too (batch 36's
    review, finding 5: ``_sentence_bounds`` steps over a heading, and
    "\\paragraph{RQ2: ...}" was left as a bare label)."""
    text = re.sub(r"\\footnote\{[^{}]*\}\s*$", "", (sentence or "").strip()).strip()
    while text and text[-1] in "}'\"\u2019\u201d)":
        text = text[:-1].rstrip()
    if text.endswith("?") or _QUESTION_LABEL.match(sentence or "") or _QUESTION_TAG.search(sentence or ""):
        return True
    if tex and start > 0:
        heading = _HEADING_BEFORE.search(tex[max(0, start - 300):start])
        if heading is not None and _QUESTION_LABEL.match(heading.group(1)):
            return True
    return False


#: The judge is told what it sees (review finding L item 4): numbers at a
#: "none" mark were removed on purpose; a mark with a chosen key prints the
#: recorded value. Everything else must say the same, and a removed number
#: that comes back in words is an added claim (batch 36's review, finding 2).
_NUMBER_JUDGE_NOTE = (
    "Note: the ORIGINAL shows [removed number] where a hand-typed number was "
    "taken out on purpose because no recorded result supports it, and "
    "[recorded value] where a hand-typed number is replaced by the recorded "
    "result of the same value. Do not report the absence of a removed number "
    "as a dropped claim. A removed number that comes back in words, or as a "
    "fraction, share or percent, IS an added claim. Report anything else the "
    "REWRITTEN adds, drops or strengthens.\n\n"
)


def _keys_still_tied(
    worded: str,
    marks: Sequence[Mapping[str, Any]],
    keys: Mapping[str, str],
    entries: Mapping[str, Mapping[str, Any]],
    superseded: Optional[Callable[[str], bool]],
    offered_keys: Callable[..., dict],
) -> list[str]:
    """Batch 36's review, finding 1: a reworded sentence may move or swap the
    marks it keeps. Each keyed mark is read again as its typed number where
    it now stands, and the tie is run there: the chosen key must still be
    offered at that place."""
    from src.number_rewrite import MARK_RE

    numbers = {str(mark["id"]).strip("«»"): str(mark["number"]) for mark in marks}
    pieces: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    cursor = 0
    length = 0
    for match in MARK_RE.finditer(worded):
        name = "n" + match.group(1)
        before = worded[cursor:match.start()]
        pieces.append(before)
        length += len(before)
        typed = numbers.get(name, "")
        spans[name] = (length, length + len(typed))
        pieces.append(typed)
        length += len(typed)
        cursor = match.end()
    pieces.append(worded[cursor:])
    probe = "".join(pieces)
    reasons: list[str] = []
    for name, key in keys.items():
        if name not in spans:
            reasons.append("a mark with a chosen key is gone: " + name)
            continue
        start, end = spans[name]
        record = offered_keys(probe, start, end, entries, superseded or (lambda _key: False))
        if key not in [item["key"] for item in record.get("offered") or []]:
            reasons.append("a mark with a chosen key no longer ties to it where it stands: " + name)
    return reasons


def _marks_into_masked(sentence: str, rel_spans: Sequence[tuple[int, int]]) -> tuple[str, dict[str, str], list[dict[str, Any]]]:
    """protect() the sentence, then put a mark in place of each flagged
    number's own placeholder occurrence (protect gives equal tokens one
    placeholder; marking is by occurrence, review finding K). Each
    placeholder occurrence is lined up with where its token starts in the
    sentence, so two equal numbers are told apart by position."""
    from src.number_rewrite import mark_id
    from src.rewrite_contract import PLACEHOLDER_RE, protect, unmask

    masked, mapping = protect(sentence)
    occurrences = []
    for match in PLACEHOLDER_RE.finditer(masked):
        origin = len(unmask(masked[:match.start()], mapping))
        occurrences.append((match, origin))
    wanted = {start: (start, end) for start, end in rel_spans}
    marks: list[dict[str, Any]] = []
    by_occurrence: dict[int, dict[str, Any]] = {}
    for position, (match, origin) in enumerate(occurrences):
        if origin not in wanted:
            continue
        start, end = wanted.pop(origin)
        value = mapping.get(match.group(0), "")
        if value.strip() != sentence[start:end]:
            raise ValueError("a flagged number is not one locked token: " + sentence[start:end])
        by_occurrence[position] = {"start": start, "end": end, "number": sentence[start:end],
                                   "trailing": value[len(value.rstrip()):]}
    if wanted:
        raise ValueError("a flagged number has no locked token of its own")
    for index, position in enumerate(sorted(by_occurrence), 1):
        item = by_occurrence[position]
        item.update({"id": mark_id(index), "index": index, "placeholder_at": position})
        marks.append(item)
    out: list[str] = []
    cursor = 0
    for position, (match, _origin) in enumerate(occurrences):
        if position not in by_occurrence:
            continue
        mark = by_occurrence[position]
        out.append(masked[cursor:match.start()])
        out.append(mark["id"] + mark["trailing"])
        cursor = match.end()
    out.append(masked[cursor:])
    return "".join(out), mapping, marks


def _make_number_rewriter(
    ctx: Any, config: dict, log: LogFn
) -> Optional[Callable[..., dict]]:
    """The Writer's turn of the number rule (batch 36), built lazily.

    rewrite_numbers(sentence, rel_spans, offers, budget) -> {
        "outcome": "keyed" | "worded" | "delete" | "failed" | "unavailable",
        "text": the new sentence (keyed or worded) or "",
        "choices": {"na": "A" | "none", ...}, "keys": {"na": key},
        "calls": model calls made, "reasons": [...], "marks": [...]}
    ``budget`` is the number of model calls still allowed in this run.
    """
    state: dict[str, Any] = {"writer": None, "failed": False}

    def _writer() -> Any:
        if state["failed"]:
            return None
        if state["writer"] is None:
            try:
                from src.agents.writer import Writer

                state["writer"] = Writer(ctx, "writer", config)
            except Exception as exc:  # noqa: BLE001 - the rule falls back to deletion
                state["failed"] = True
                log(
                    "Finalize (b): Writer number callable unavailable ("
                    + type(exc).__name__ + ": " + str(exc) + ")"
                )
                return None
        return state["writer"]

    def rewrite_numbers(
        sentence: str,
        rel_spans: Sequence[tuple[int, int]],
        offers: Sequence[Mapping[str, Any]],
        budget: int,
        entries: Optional[Mapping[str, Mapping[str, Any]]] = None,
        superseded: Optional[Callable[[str], bool]] = None,
    ) -> dict[str, Any]:
        from src import number_rewrite as NR
        from src.number_keys import offered_keys
        from src.rewrite_contract import (
            JUDGE_PROMPT,
            append_rewrite_log,
            parse_judge_payload,
            unmask,
            validate_rewrite,
        )

        record: dict[str, Any] = {
            "outcome": "failed", "text": "", "choices": {}, "keys": {},
            "calls": 0, "reasons": [], "marks": [],
        }
        writer = _writer()
        if writer is None:
            record["outcome"] = "unavailable"
            return record
        try:
            masked, mapping, marks = _marks_into_masked(sentence, rel_spans)
        except ValueError as exc:
            # A number the lock step holds in one token with another (a range
            # such as ".62--.88"): no call is made, so the sentence has no
            # turn and is left, never deleted (batch 36's review, 11a).
            record["outcome"] = "unmarked"
            record["reasons"].append(str(exc))
            return record
        record["marks"] = [
            {"id": mark["id"], "number": mark["number"],
             "offered": [item["key"] for item in (offer.get("offered") or [])],
             "equal_value": offer.get("equal_value"), "cut": offer.get("cut")}
            for mark, offer in zip(marks, offers)
        ]
        prompt = NR.number_prompt(masked, marks, offers)
        log_path = os.path.join(str(getattr(ctx, "output_dir", "") or ""), "rewrites.json")
        attempts = int(_finalize_config(config).get("rewrite_attempts", 2) or 2)
        # A turn is "failed" (and its sentence may be deleted) only when every
        # attempt was made and refused on what the Writer sent. A turn cut
        # short by the cap or by a call that failed is "cut_short": the
        # sentence is left and recorded (second look, finding 3).
        refused = 0
        cut = False
        for attempt in range(1, max(1, attempts) + 1):
            if record["calls"] >= budget:
                record["reasons"].append("the run's cap of number-rule model calls is reached")
                cut = True
                break
            try:
                raw = writer.call_llm(prompt, max_tokens=800)
            except Exception as exc:  # noqa: BLE001 - a failed call cuts the turn short
                record["calls"] += 1
                record["reasons"].append("writer call raised " + type(exc).__name__)
                cut = True
                continue
            record["calls"] += 1
            reply = NR.parse_number_reply(str(raw or ""), [mark["id"] for mark in marks])
            reasons: list[str] = []
            cut_here = False
            judge: Optional[dict] = None
            if reply["delete"]:
                record["outcome"] = "delete"
                append_rewrite_log(log_path, {"kind": "number_rule", "attempt": attempt,
                                              "accepted": True, "reasons": ["DELETE"],
                                              "original": sentence, "output": "DELETE"})
                return record
            if reply["error"]:
                reasons.append(reply["error"])
            keys: dict[str, str] = {}
            dropped: list[str] = []
            if not reasons:
                for mark, offer in zip(marks, offers):
                    name = mark["id"].strip(NR.MARK_OPEN + NR.MARK_CLOSE)
                    choice = reply["choices"].get(name)
                    if choice == "none":
                        dropped.append(name)
                        continue
                    offered = list(offer.get("offered") or [])
                    index = NR.LETTERS.find(str(choice))
                    if index < 0 or index >= len(offered):
                        reasons.append("a letter that was not offered for " + name)
                        continue
                    keys[name] = offered[index]["key"]
            candidate = ""
            if not reasons and not dropped:
                # Every mark keyed: nothing is reworded; the host writes the keys.
                candidate = NR.write_keys(unmask(masked, mapping), keys)
                outcome = "keyed"
            elif not reasons:
                worded = reply["sentence"] or ""
                if not worded:
                    reasons.append("a mark is answered none and no sentence was given")
                else:
                    reasons.extend(NR.check_marks(masked, worded, keys.keys(), dropped))
                    # Batch 37: the marks answered "none" are passed, so a
                    # backslash sequence that goes with its removed number
                    # ("97.5\%") is not refused (round 108's design review,
                    # finding 2).
                    reasons.extend(NR.check_reply(masked, worded, keys.keys(), dropped))
                    if re.search(
                        r"\[(?:none|na|n/a|removed(?:\s+number)?|recorded\s+value|omitted|placeholder)\]",
                        worded,
                        re.IGNORECASE,
                    ):
                        reasons.append("sentence contains a literal placeholder bracket such as [none]")
                    _ok, contract = validate_rewrite(
                        sentence, masked, worded, mapping, mode="sentence"
                    )
                    reasons.extend(contract)
                    if not reasons and keys and entries is not None:
                        reasons.extend(_keys_still_tied(
                            unmask(worded, mapping), marks, keys, entries, superseded, offered_keys
                        ))
                if not reasons and record["calls"] < budget:
                    shown_original = masked
                    for name in dropped:
                        shown_original = shown_original.replace(
                            NR.MARK_OPEN + name + NR.MARK_CLOSE, "[removed number]")
                    for name in keys:
                        shown_original = shown_original.replace(
                            NR.MARK_OPEN + name + NR.MARK_CLOSE, "[recorded value]")
                    shown_rewrite = worded
                    for name in keys:
                        shown_rewrite = shown_rewrite.replace(
                            NR.MARK_OPEN + name + NR.MARK_CLOSE, "[recorded value]")
                    judge_prompt = _NUMBER_JUDGE_NOTE + JUDGE_PROMPT.replace(
                        "<<<ORIGINAL>>>", unmask(shown_original, mapping)
                    ).replace("<<<REWRITTEN>>>", unmask(shown_rewrite, mapping))
                    try:
                        judged = writer.call_llm(judge_prompt, max_tokens=800, temperature_override=0)
                    except Exception as exc:  # noqa: BLE001 - a judge failure rejects
                        record["calls"] += 1
                        reasons.append("judge raised " + type(exc).__name__)
                        cut_here = True
                    else:
                        record["calls"] += 1
                        judge = parse_judge_payload(str(judged or ""))
                        reasons.extend(
                            "judge: " + str(item)
                            for name in ("claims_added", "claims_dropped", "claims_strengthened")
                            for item in (judge.get(name) or [])
                        )
                elif not reasons:
                    reasons.append("the run's cap of number-rule model calls is reached before the judge")
                    cut_here = True
                if not reasons:
                    candidate = NR.write_keys(unmask(worded, mapping), keys)
                    outcome = "worded"
            if not reasons and candidate:
                if not _latex_safe_sentence(candidate) or candidate.count("$") % 2 != sentence.count("$") % 2:
                    reasons.append("the new sentence is not LaTeX-safe")
            append_rewrite_log(log_path, {
                "kind": "number_rule", "attempt": attempt, "accepted": not reasons,
                "reasons": list(reasons), "judge": judge, "original": sentence,
                "output": str(raw or ""), "choices": reply.get("choices"), "keys": keys,
            })
            if not reasons:
                record.update({"outcome": outcome, "text": candidate,
                               "choices": reply["choices"], "keys": keys})
                return record
            record["reasons"].extend(reasons)
            if cut_here:
                cut = True
            else:
                refused += 1
        record["outcome"] = "failed" if (refused >= max(1, attempts) and not cut) else "cut_short"
        return record

    def unavailable() -> bool:
        return bool(state["failed"])

    rewrite_numbers.unavailable = unavailable  # type: ignore[attr-defined]
    return rewrite_numbers


def _number_rule_entries(output_dir: str) -> tuple[dict, Callable[[str], bool]]:
    """numbers.tex through the pipeline's own reader, and batch 34's test of
    a key the agents never see (only in a run whose estimates the engine
    computed)."""
    from src.released_facts import numbers_tex_entries
    from src.results_view import engine_superseded_key

    entries = numbers_tex_entries(_read_text(os.path.join(output_dir, "numbers.tex")))
    if "results.engine.population.n" in entries:
        return entries, engine_superseded_key
    return entries, (lambda key: False)


def _only_kept_thresholds(
    tex: str,
    sentence: str,
    start: int,
    end: int,
    norm: str,
    kept_pairs: set,
    spans_of: Callable[[str], list],
    role_of: Callable[[str, int, int], str],
) -> bool:
    """Phase 1j batch 40: every unkeyed decimal of this sentence is a kept
    threshold (same digits, kept for this sentence, the role "rule" at its
    own place)."""
    inner = [span for span in spans_of(tex) if start <= span["start"] and span["end"] <= end]
    return bool(inner) and all(
        (norm, tex[span["start"]:span["end"]]) in kept_pairs
        and role_of(sentence, span["start"] - start, span["end"] - start) == "rule"
        for span in inner
    )


def _apply_prose_decimal_rule(
    tex: str,
    output_dir: str,
    config: dict,
    rewrite_sentences: Optional[Callable[..., str]],
    log: LogFn,
    rewrite_numbers: Optional[Callable[..., dict]] = None,
) -> tuple[str, dict]:
    """Section 2.2, rebuilt in Phase 1j batch 36 (docs/b36_design.md).

    1. The Writer's turn, one call a flagged sentence, going on past a
       sentence it cannot handle: each unsupported number is marked; the
       host offers the keys it can tie to the sentence (src.number_keys);
       the Writer picks a key by letter or "none" and, for "none", rewords
       the sentence without that number, or answers DELETE. The host writes
       the keys. At most NUMBER_RULE_MAX_CALLS model calls in a run.
    2. Deletion after a failed turn, as before, with three changes: text
       inside a float, a note or a caption is the host's and is never
       deleted; a research question or a hypothesis is never deleted by this
       rule (a narrowed rule, class B); the loop goes on past a sentence it
       cannot cut. What stays is recorded and the check battery reports it.
    3. Phase 1j batch 40: a number whose role is "rule" (a threshold, a
       cutoff, a criterion) is not marked. Rewording cannot make a threshold
       right, only drop it or make it general (round 108's three stops), and
       deleting its sentence leaves a hole. It stays as typed and is recorded
       in kept_rule_numbers: "verified" when a rule key is offered for it,
       "differs" when a rule key the sentence names prints another value
       (often no error: the conventional .50 set against the run's own
       threshold; read, not sent), "unverified" otherwise. A sentence left
       with no mark gets no turn.
    """
    from src.number_audit import prose_unkeyed_decimal_spans
    from src.number_keys import named_rule_keys, number_role, offered_for_sentence, rule_number_verdict

    finalize_cfg = _finalize_config(config)
    result: dict[str, Any] = {
        "ran": False,
        "rewritten": 0,
        "deleted": 0,
        "unchanged_rewrites": 0,
        "remaining": None,
        "deleted_sentences": [],
        "error": None,
        "keyed_numbers": 0,
        "keyed_sentences": 0,
        "worded_sentences": 0,
        "deleted_on_request": 0,
        "deleted_after_failure": 0,
        "kept_questions": [],
        "left_unsafe": 0,
        "left_without_turn": [],
        "host_findings": 0,
        "kept_rule_numbers": [],
        "calls": 0,
        "cap_reached": False,
        "sentences": [],
    }
    findings = _prose_decimal_findings(tex)
    if findings is None:
        result["error"] = "number_audit.audit_tex unavailable"
        return tex, result
    result["ran"] = True
    if rewrite_numbers is None:
        # A caller with the sentence rewriter only (the older tests) keeps the
        # rule as it was before batch 36.
        return _apply_prose_decimal_rule_legacy(tex, output_dir, config, rewrite_sentences, log)
    max_edits = _safe_int(finalize_cfg.get("max_prose_edits"), 40)
    entries, superseded = _number_rule_entries(output_dir)
    handled: set[str] = set()
    failed_turns: set[str] = set()
    # Batch 40: (sentence, number) pairs left as typed because they state a
    # rule; the deletion pass below skips them and does not list them as
    # left without a turn.
    kept_pairs: set[tuple[str, str]] = set()
    turns = 0
    while turns < max_edits:
        spans = [
            span for span in prose_unkeyed_decimal_spans(tex)
            if not _inside_host_text(tex, span["start"])
        ]
        target = None
        for span in spans:
            bounds = _sentence_bounds(tex, span["start"], span["end"])
            if bounds is None:
                continue
            sentence, start, end = bounds
            if " ".join(sentence.split()) in handled:
                continue
            if _sentence_boundary_unsafe(tex, _protected_mask(tex), start, end):
                continue
            target = (sentence, start, end)
            break
        if target is None:
            break
        sentence, start, end = target
        norm = " ".join(sentence.split())
        handled.add(norm)
        rel = [
            (span["start"] - start, span["end"] - start)
            for span in spans
            if start <= span["start"] and span["end"] <= end
        ]
        offers = offered_for_sentence(sentence, rel, entries, superseded)
        # Batch 40: a rule number stays as typed; only the rest is marked for
        # the Writer. How it stands against the record is kept for the
        # readers (verified, differs, unverified).
        kept_here: list[dict[str, Any]] = []
        marked_rel: list[tuple[int, int]] = []
        marked_offers: list[dict[str, Any]] = []
        for (rel_start, rel_end), offer in zip(rel, offers):
            number = sentence[rel_start:rel_end]
            if offer.get("role") == "rule":
                named = named_rule_keys(sentence, rel_start, rel_end, entries, superseded)
                verdict, key = rule_number_verdict(number, offer, named)
                item = {"number": number, "verdict": verdict, "key": key, "sentence": sentence[:400]}
                if verdict == "differs":
                    item["named"] = [{"key": entry["key"], "rendered": entry["rendered"]} for entry in named]
                kept_here.append(item)
                continue
            marked_rel.append((rel_start, rel_end))
            marked_offers.append(offer)
        if kept_here:
            result["kept_rule_numbers"].extend(kept_here)
            kept_pairs.update((norm, item["number"]) for item in kept_here)
        if not marked_rel:
            result["sentences"].append({
                "sentence": sentence[:400],
                "numbers": [offer.get("number") for offer in offers],
                "offered": [[item["key"] for item in offer.get("offered") or []] for offer in offers],
                "outcome": "kept",
                "kept": [item["number"] for item in kept_here],
                "calls": 0,
            })
            continue
        turns += 1
        rel, offers = marked_rel, marked_offers
        budget = NUMBER_RULE_MAX_CALLS - result["calls"]
        if budget <= 0:
            # Batch 40 (its review): the loop goes on past the cap, so that a
            # later sentence holding only thresholds is still kept and
            # recorded; a sentence with marks gets no turn and is left.
            result["cap_reached"] = True
            continue
        turn = rewrite_numbers(
            sentence, rel, offers, budget, entries=entries, superseded=superseded
        )
        result["calls"] += int(turn.get("calls") or 0)
        entry = {
            "sentence": sentence[:400],
            "numbers": [offer.get("number") for offer in offers],
            "offered": [[item["key"] for item in offer.get("offered") or []] for offer in offers],
            "outcome": turn.get("outcome"),
            "choices": turn.get("choices") or {},
            "keys": turn.get("keys") or {},
            "reasons": list(turn.get("reasons") or [])[:6],
            "calls": turn.get("calls"),
        }
        if kept_here:
            entry["kept"] = [item["number"] for item in kept_here]
        outcome = turn.get("outcome")
        if outcome in ("keyed", "worded") and turn.get("text"):
            new = str(turn["text"])
            tex = tex[:start] + new + tex[end:]
            handled.add(" ".join(new.split()))
            kept_pairs.update((" ".join(new.split()), item["number"]) for item in kept_here)
            entry["after"] = new[:400]
            result["rewritten"] += 1
            result["keyed_numbers"] += len(turn.get("keys") or {})
            if outcome == "keyed":
                result["keyed_sentences"] += 1
            else:
                result["worded_sentences"] += 1
        elif outcome == "failed":
            failed_turns.add(" ".join(sentence.split()))
        if outcome == "delete":
            if _is_question_or_hypothesis(sentence, tex, start):
                if sentence[:400] not in result["kept_questions"]:
                    result["kept_questions"].append(sentence[:400])
                entry["after"] = "kept: a research question or hypothesis is never deleted by this rule"
            else:
                tex = tex[:start] + tex[end:]
                for item in kept_here:
                    # Batch 40 (its review): the threshold went with it.
                    item["sentence_deleted"] = True
                result["deleted"] += 1
                result["deleted_on_request"] += 1
                result["deleted_sentences"].append({
                    "section": "prose", "reason": "prose_unkeyed_decimal",
                    "sentence": sentence[:400], "detail": "deleted on the Writer's DELETE",
                })
                entry["after"] = "deleted on the Writer's DELETE"
        result["sentences"].append(entry)
        if outcome == "unavailable":
            break
    if getattr(rewrite_numbers, "unavailable", lambda: False)():
        result["error"] = (
            "number callable unavailable; prose-decimal deletion rule not applied"
        )
        result["remaining"] = len(_prose_decimal_findings(tex) or [])
        return tex, result
    # Deletion after a failed turn only: a sentence with no turn (past the
    # cap, one the marks could not be set in, a repeat of a handled one) is
    # left and reported (batch 36's review, finding 4).
    skip: set[str] = set()
    attempted = 0
    while attempted < max_edits:
        pick = None
        for finding in _prose_decimal_findings(tex) or []:
            span = _finding_span(tex, finding)
            if span is None or _inside_host_text(tex, span[0]):
                continue
            bounds = _sentence_bounds(tex, span[0], span[1])
            if bounds is None:
                continue
            sentence, start, end = bounds
            norm = " ".join(sentence.split())
            if norm not in failed_turns and _only_kept_thresholds(
                tex, sentence, start, end, norm, kept_pairs, prose_unkeyed_decimal_spans, number_role
            ):
                # Batch 40: a sentence whose unkeyed decimals are all kept
                # thresholds is neither deleted nor listed as left without a
                # turn. The audit keeps one finding per sentence (its first
                # decimal), so the test is on the whole sentence: a failed
                # turn, or any other unkeyed decimal, is handled as before
                # (the review of batch 40 and its second look: "0.10
                # threshold ... was 0.031" with a refused turn stood).
                continue
            if norm in skip:
                continue
            if _sentence_boundary_unsafe(tex, _protected_mask(tex), start, end):
                skip.add(norm)
                result["left_unsafe"] += 1
                continue
            if _is_question_or_hypothesis(sentence, tex, start):
                skip.add(norm)
                if sentence[:400] not in result["kept_questions"]:
                    result["kept_questions"].append(sentence[:400])
                continue
            if norm not in failed_turns:
                skip.add(norm)
                result["left_without_turn"].append(sentence[:400])
                continue
            pick = (finding, sentence, start, end)
            break
        if pick is None:
            break
        attempted += 1
        finding, sentence, start, end = pick
        tex = tex[:start] + tex[end:]
        gone = " ".join(sentence[:400].split())
        for item in result["kept_rule_numbers"]:
            if " ".join(str(item.get("sentence") or "").split()) == gone:
                # Batch 40 (its review): the threshold went with it.
                item["sentence_deleted"] = True
        result["deleted"] += 1
        result["deleted_after_failure"] += 1
        result["deleted_sentences"].append({
            "section": "prose", "reason": "prose_unkeyed_decimal",
            "sentence": sentence[:400],
            "detail": finding.get("detail") or finding.get("snippet") or "",
        })
        log("Finalize (b): deleted a sentence that still stated an unsupported number after the Writer's turn: " + sentence[:140])
    leftover = _prose_decimal_findings(tex) or []
    result["remaining"] = len(leftover)
    host = 0
    for finding in leftover:
        span = _finding_span(tex, finding)
        if span is not None and _inside_host_text(tex, span[0]):
            host += 1
    result["host_findings"] = host
    if tex != _read_text(os.path.join(output_dir, "paper.tex")):
        with open(os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8") as fh:
            fh.write(tex)
        log(
            "Finalize (b): number rule keyed " + str(result["keyed_numbers"])
            + " number(s), reworded " + str(result["worded_sentences"])
            + " and deleted " + str(result["deleted"]) + " sentence(s); kept "
            + str(len(result["kept_rule_numbers"])) + " rule number(s) as typed"
        )
    return tex, result


def _collect_manuscript_checks(
    output_dir: str, config: dict, tex: str
) -> tuple[Optional[dict], list[dict], dict, Optional[str], Optional[str]]:
    """(summary, findings, fail_closed, unavailable, error) for prose checks."""
    fail_closed = {"placeholder_text": False, "figure_caption_mismatch": False}
    try:
        from src.manuscript_checks import run_manuscript_checks
    except ImportError:
        return (
            None,
            [],
            fail_closed,
            "src.manuscript_checks.run_manuscript_checks",
            None,
        )
    try:
        summary = run_manuscript_checks(output_dir, config=config, tex=tex)
    except TypeError:
        try:
            summary = run_manuscript_checks(output_dir)
        except Exception as exc:  # noqa: BLE001 - reported as a check error
            return None, [], fail_closed, None, type(exc).__name__ + ": " + str(exc)
    except Exception as exc:  # noqa: BLE001 - reported as a check error
        return None, [], fail_closed, None, type(exc).__name__ + ": " + str(exc)
    findings = []
    if isinstance(summary, dict):
        findings = [
            _as_finding(item, "manuscript_checks")
            for item in (summary.get("findings") or [])
        ]
        reported = summary.get("fail_closed") or {}
        # Phase 1e: the producer's own fail_closed dict is authoritative and
        # may name new codes; copy every boolean flag, not just the 1d keys.
        if isinstance(reported, dict):
            for key, value in reported.items():
                if isinstance(value, bool):
                    fail_closed[key] = bool(fail_closed.get(key, False) or value)
    for finding in findings:
        if finding.get("code") in fail_closed:
            fail_closed[finding["code"]] = True
    raw_errors = summary.get("errors") if isinstance(summary, dict) else None
    if isinstance(raw_errors, list) and raw_errors:
        # A prose check that crashed did not run. "The detector did not run"
        # is an unknown, not a clean result -- the same rule the invariant
        # battery's battery_error signal exists for.
        return (
            summary,
            findings,
            fail_closed,
            None,
            "crash(es) in "
            + str(len(raw_errors))
            + " manuscript check(s): "
            + "; ".join(str(item) for item in raw_errors[:5]),
        )
    return summary, findings, fail_closed, None, None


def _collect_number_audit(
    output_dir: str, config: dict, tex: str, results: dict, data_report: dict
) -> tuple[Optional[dict], list[dict], Optional[str], Optional[str]]:
    """(summary, findings, unavailable, error) for the number audit."""
    try:
        from src.number_audit import audit_numbers
    except ImportError:
        return None, [], "src.number_audit.audit_numbers", None
    try:
        summary = audit_numbers(
            output_dir,
            results=results,
            data_report=data_report,
            tex=tex,
            config=config,
        )
    except TypeError:
        try:
            summary = audit_numbers(output_dir)
        except Exception as exc:  # noqa: BLE001
            return None, [], None, type(exc).__name__ + ": " + str(exc)
    except Exception as exc:  # noqa: BLE001
        return None, [], None, type(exc).__name__ + ": " + str(exc)
    if isinstance(summary, list):
        findings = summary
        summary = {"findings": summary}
    elif isinstance(summary, dict):
        findings = summary.get("findings") or []
    else:
        findings = []
        summary = {"findings": []}
    return (
        summary,
        [_as_finding(item, "number_audit") for item in findings],
        None,
        None,
    )


def _collect_methods_checks(
    output_dir: str,
    config: dict,
    results: dict | None = None,
    tex: str = "",
    write: bool = True,
) -> tuple[list[dict], Optional[dict], Optional[str]]:
    """Section 4 methods findings (subgroup CI, imbalance, calibration, SHAP).

    Phase 1e section 6.4 adds the claim rules (E_VALUE_SEMANTICS,
    WELL_ESTIMATED_WITHOUT_EQUIVALENCE_BOUND, EXCLUDED_EFFECT_NOT_FROM_PRIMARY)
    as ADVISORY findings: recorded, never promoted to a release fact by this
    module (the owner-approved fail-closed list is unchanged).
    """
    try:
        from src.methods_checks import run_methods_checks
    except ImportError:
        return [], None, None
    spec = _read_json(os.path.join(output_dir, "research_spec.json"))
    # Batch 41: ``write=False`` (a recompute of a released folder) is passed
    # on, so the checks write no record into the folder they read.
    options: dict[str, Any] = {"config": config, "spec": spec if isinstance(spec, dict) else None}
    if not write:
        options["write"] = False
    try:
        summary = run_methods_checks(output_dir, **options)
    except TypeError:
        if not write:
            return [], None, "TypeError: run_methods_checks takes no write argument"
        try:
            summary = run_methods_checks(output_dir)
        except Exception as exc:  # noqa: BLE001 - advisory check
            return [], None, type(exc).__name__ + ": " + str(exc)
    except Exception as exc:  # noqa: BLE001 - advisory check
        return [], None, type(exc).__name__ + ": " + str(exc)
    findings = []
    if isinstance(summary, dict):
        findings = [
            _as_finding(item, "methods_checks")
            for item in (summary.get("findings") or [])
        ]
    # Phase 1e section 6.4 claim rules: advisory findings only.
    try:
        from src.methods_checks import claim_rule_findings

        claim_findings = claim_rule_findings(
            results,
            tex,
            spec if isinstance(spec, dict) else None,
        )
    except Exception as exc:  # noqa: BLE001 - recorded as an advisory error
        return findings, (summary if isinstance(summary, dict) else {}), (
            type(exc).__name__ + ": " + str(exc)
        )
    seen = {(finding.get("code"), finding.get("message")) for finding in findings}
    for item in claim_findings or []:
        if not isinstance(item, dict):
            continue
        finding = _as_finding(item, "methods_checks")
        marker = (finding.get("code"), finding.get("message"))
        if marker in seen:
            continue
        seen.add(marker)
        findings.append(finding)
    return findings, (summary if isinstance(summary, dict) else {}), None


def _collect_cited_canon_counts(output_dir: str) -> dict:
    """PHASE1I section 5.4 (I34/K15): the canon works the bibliography cites.

    The canon minimum is the Writer's job too: the Methods section must cite
    the source of each estimator/model it uses, from the methods canon. This
    records the counts finalize measured on the rebuilt bibliography -- the
    same field names the E4 report uses (scripts/phase1i_reference_positions.py
    / literature_quality.released_reference_audit), so the report and the run
    record cannot disagree:
        canon_counts {topic_canon, methods_canon}, canon_requirement
        {met, required}, non_core_share, entry_completeness {n_entries,
        n_complete, share, definition, n_unverified_misc}.
    Unobservable values are None, never invented.
    """
    from src.bibliography import bibliography_completeness
    from src.literature_quality import released_reference_audit

    bib_path = os.path.join(output_dir, "references.bib")
    if not os.path.exists(bib_path):
        return {
            "available": False,
            "why": "no references.bib in the run directory",
        }
    try:
        with open(bib_path, encoding="utf-8", errors="replace") as handle:
            bib_text = handle.read()
    except OSError as exc:
        return {"available": False, "why": "unreadable references.bib: " + str(exc)}
    record: dict = {"available": True}
    try:
        audit = released_reference_audit(output_dir)
        record["canon_counts"] = audit.get("canon_counts")
        record["canon_requirement"] = audit.get("canon_requirement")
        venue_audit = audit.get("venue_audit") or {}
        record["non_core_share"] = venue_audit.get("non_core_share")
        record["references_age"] = audit.get("reference_age")
        record["audit_ok"] = audit.get("ok")
    except Exception as exc:  # noqa: BLE001 - a record never blocks the release
        record["audit_error"] = type(exc).__name__ + ": " + str(exc)
    completeness = bibliography_completeness(bib_text)
    record["entry_completeness"] = {
        key: completeness.get(key)
        for key in (
            "n_entries",
            "n_complete",
            "share",
            "n_unverified_misc",
            "definition",
        )
    }
    record["n_incomplete_entries"] = completeness.get("n_incomplete")
    record["source"] = (
        "src.finalize._collect_cited_canon_counts on the rebuilt "
        "references.bib (literature_quality.released_reference_audit + "
        "bibliography.bibliography_completeness)"
    )
    return record


def _collect_literature_audit(
    output_dir: str,
) -> tuple[list[dict], Optional[dict], Optional[str]]:
    """F26/F27 reference-age and venue findings for this run's bibliography."""
    try:
        from src.literature_quality import audit_references_file
    except ImportError:
        return [], None, None
    bib_path = os.path.join(output_dir, "references.bib")
    if not os.path.exists(bib_path):
        return [], None, None
    try:
        raw = audit_references_file(bib_path)
    except Exception as exc:  # noqa: BLE001 - advisory check
        return [], None, type(exc).__name__ + ": " + str(exc)
    findings = [
        _as_finding(item, "literature_quality")
        for item in (raw if isinstance(raw, list) else [])
    ]
    return findings, {"n_findings": len(findings)}, None


def _collect_table_audit(output_dir: str) -> tuple[list[dict], Optional[str]]:
    """F18 table-layout findings from the tables track, when it exposes them.

    Advisory: these codes are recorded and calibrated against the fixture,
    but they are not among the owner-approved fail-closed facts. A table
    track that predates audit_tables is skipped, not treated as a failure.
    """
    try:
        from src.tables import audit_tables
    except ImportError:
        return [], None
    try:
        raw = audit_tables(output_dir)
    except Exception as exc:  # noqa: BLE001 - advisory check, never fatal
        return [], type(exc).__name__ + ": " + str(exc)
    if not isinstance(raw, list):
        return [], None
    return [_as_finding(item, "table_audit") for item in raw], None


def _collect_writer_contract(output_dir: str) -> tuple[list[dict], dict]:
    """The Writer's own contract findings, when it recorded any.

    The Writer writes writer_contract_findings.json beside the paper. Missing
    file is a fact about an older run, not an unavailable check: the
    figure/text contract is still checked by figure_contract and the
    manuscript checks.
    """
    payload = _read_json(os.path.join(output_dir, "writer_contract_findings.json"))
    fail_closed = {"figure_caption_mismatch": False}
    if not isinstance(payload, dict):
        return [], fail_closed
    raw = payload.get("findings") or payload.get("violations") or []
    findings = [
        _as_finding(item, "writer_contract")
        for item in raw
        if isinstance(item, dict)
    ]
    for finding in findings:
        if finding.get("code") == "figure_caption_mismatch":
            fail_closed["figure_caption_mismatch"] = True
    return findings, fail_closed


def _collect_figure_contract(
    output_dir: str, config: dict, results: dict
) -> tuple[Optional[dict], list[dict], dict, Optional[str], Optional[str]]:
    """(summary, findings, fail_closed, unavailable, error) for figure checks."""
    fail_closed = {"figure_caption_mismatch": False}
    try:
        from src.figure_contract import check_figure_contract
    except ImportError:
        return None, [], fail_closed, "src.figure_contract.check_figure_contract", None
    try:
        summary = check_figure_contract(output_dir, results=results, config=config)
    except TypeError:
        try:
            summary = check_figure_contract(output_dir)
        except Exception as exc:  # noqa: BLE001
            return None, [], fail_closed, None, type(exc).__name__ + ": " + str(exc)
    except Exception as exc:  # noqa: BLE001
        return None, [], fail_closed, None, type(exc).__name__ + ": " + str(exc)
    findings: list[dict] = []
    if isinstance(summary, dict):
        findings = [
            _as_finding(item, "figure_contract")
            for item in (summary.get("findings") or [])
        ]
    # Owner's fact definition (Lead ruling, 2026-11-01): only an OBSERVED
    # disagreement blocks -- the recorded sidecar metadata names a different
    # model/estimand/binning/value than the caption or the text. A figure with
    # no sidecar whose caption still makes a model-specific claim is the F10/
    # F11 root case and is reported (advisory), but it is absences, not an
    # observed mismatch, so it stays out of the fail-closed fact.
    for finding in findings:
        if finding.get("code") != "figure_caption_mismatch":
            continue
        kind = str(finding.get("kind") or "")
        severity = str(finding.get("severity") or "")
        # The owner's fact is "the figure's metadata names a DIFFERENT model or
        # estimand than its caption or text". estimand/binning/values are
        # always a disagreement; a model finding blocks when it is critical
        # (a wrong model is actually named). "says 'the best model' without
        # naming it" is a phrasing defect in the same family: the prose pass
        # names it deterministically, so it is reported, not fail-closed.
        if kind in ("estimand", "binning", "values") or (
            kind == "model" and severity == "critical"
        ):
            fail_closed["figure_caption_mismatch"] = True
    return summary, findings, fail_closed, None, None


# ---------------------------------------------------------------------------
# Check calibration: a check may only be called passing once its recall on
# the labelled fixture has been measured (Phase 1d section 2.1)
# ---------------------------------------------------------------------------

#: Repo-relative defaults for the check calibration record and the recall run.
DEFAULT_FIXTURE_CALIBRATION = "tests/fixtures/p1j_dropout_r1/check_calibration.json"
DEFAULT_FIXTURE_RECALL = "runs/phase1d_fixture_recall.json"

#: Finding codes that are the same check under a different name.
_CHECK_ALIASES: dict[str, str] = {
    "placeholder_text": "placeholder_author",
    "ms_sentence_lowercase_start": "broken_sentence_fragment",
    "ms_colleagues_no_author": "broken_sentence_fragment",
    "ms_duplicate_section": "duplicate_limitations_section",
    "ms_running_head": "running_head_truncated",
    "ms_cluster_size_mismatch": "icc_cluster_arithmetic",
    "ms_table_column_mismatch": "table_column_absent",
    "ms_subgroup_claim_no_interval": "subgroup_no_ci",
    "table_empty_metric_columns": "empty_table_columns",
    "table_thousands_separator_missing": "thousands_separator_missing",
    "missing_subgroup_ci": "subgroup_no_ci",
    "absent_class_weight": "class_weight_mismatch",
    "shap_array_shape_unhandled": "shap_bug_as_limitation",
    "ms_empty_metric_columns": "empty_table_columns",
    "ms_thousands_separator_missing": "thousands_separator_missing",
}

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _repo_path(value: str) -> str:
    if not value:
        return ""
    path = os.path.expanduser(str(value))
    if os.path.isabs(path):
        return path
    return os.path.join(_REPO_ROOT, path)


def _normalise_check_name(value: str) -> str:
    normalised = re.sub(r"[^a-z0-9]+", "", str(value).lower())
    if normalised.startswith("ms"):
        normalised = normalised[2:]
    return normalised


def _load_fixture_calibration(config: dict) -> dict:
    """The per-check recall record written by scripts/fixture_recall.py."""
    finalize_cfg = _finalize_config(config)
    candidates = []
    configured = finalize_cfg.get("fixture_calibration")
    if configured:
        candidates.append(_repo_path(str(configured)))
    candidates.append(_repo_path(DEFAULT_FIXTURE_CALIBRATION))
    for path in candidates:
        payload = _read_json(path)
        if isinstance(payload, dict) and isinstance(payload.get("checks"), dict):
            return {
                "available": True,
                "path": path,
                "checks": payload["checks"],
                "n_deterministic": _int_or_none(payload.get("n_deterministic")),
                "generated": payload.get("generated"),
            }
    return {
        "available": False,
        "path": candidates[-1] if candidates else "",
        "checks": {},
        "n_deterministic": None,
        "generated": None,
    }


def _load_fixture_recall(config: dict) -> dict:
    """The recall run's clean-copy false-positive counts, when present."""
    finalize_cfg = _finalize_config(config)
    candidates = []
    configured = finalize_cfg.get("fixture_recall")
    if configured:
        candidates.append(_repo_path(str(configured)))
    candidates.append(_repo_path(DEFAULT_FIXTURE_RECALL))
    for path in candidates:
        payload = _read_json(path)
        if isinstance(payload, dict):
            return {
                "available": True,
                "path": path,
                "clean_copy_false_positives": payload.get("clean_findings") or {},
                "clean_findings_available": payload.get("clean_findings_available"),
                "n_caught": _int_or_none(payload.get("n_caught")),
                "n_deterministic": _int_or_none(payload.get("n_deterministic")),
            }
    return {
        "available": False,
        "path": candidates[-1] if candidates else "",
        "clean_copy_false_positives": {},
        "clean_findings_available": None,
        "n_caught": None,
        "n_deterministic": None,
    }


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _resolve_calibration(code: str, checks: dict) -> Optional[dict]:
    """The calibration entry for a finding code, or None when unmeasured."""
    raw = str(code or "")
    if not raw:
        return None
    if raw in checks:
        return checks[raw]
    lowered = raw.lower()
    if lowered in checks:
        return checks[lowered]
    normalised = _normalise_check_name(raw)
    for name, entry in checks.items():
        if _normalise_check_name(name) == normalised:
            return entry
    alias = _CHECK_ALIASES.get(lowered) or _CHECK_ALIASES.get(normalised)
    if alias:
        for name, entry in checks.items():
            if _normalise_check_name(name) == _normalise_check_name(alias):
                return entry
    # Conservative containment last: a longer code may carry a measured
    # check's name, e.g. MS_PIPELINE_JARGON and pipeline_jargon.
    for name, entry in checks.items():
        candidate = _normalise_check_name(name)
        if len(candidate) >= 6 and (
            candidate in normalised or normalised in candidate
        ):
            return entry
    return None


def _calibration_annotation(
    findings: list[dict], config: dict
) -> dict:
    """Annotate every observed check code with its fixture calibration.

    A code whose recall on the labeled fixture has NOT been measured is not
    a passing check: its calibrated flag is None and it is listed as
    UNVALIDATED. That is what keeps "0 findings" from reading as "clean"
    for a detector nobody has calibrated.
    """
    calibration = _load_fixture_calibration(config)
    recall = _load_fixture_recall(config)
    checks = calibration.get("checks") or {}
    by_code: dict[str, dict] = {}
    for finding in findings:
        code = str(finding.get("code") or "unspecified")
        entry = _resolve_calibration(code, checks)
        annotation: dict[str, Any] = {
            "check": None,
            "calibrated": None,
            "recall": None,
        }
        if isinstance(entry, dict):
            annotation = {
                "check": str(entry.get("name") or code),
                "calibrated": bool(entry.get("calibrated")),
                "recall": _float_or_none(entry.get("recall")),
                "n_items": _int_or_none(entry.get("n_items")),
                "n_caught": _int_or_none(entry.get("n_caught")),
            }
        finding["calibration"] = annotation
        observed = by_code.setdefault(
            code,
            {
                "calibrated": None,
                "recall": None,
                "check": annotation["check"],
                "n_findings": 0,
            },
        )
        observed["n_findings"] += 1
        if observed["calibrated"] is None:
            observed["calibrated"] = annotation["calibrated"]
            observed["recall"] = annotation["recall"]
            observed["check"] = annotation["check"]
    unvalidated = sorted(
        code
        for code, entry in by_code.items()
        if entry.get("calibrated") is not True
    )
    fixture_checks = {
        name: {
            "calibrated": bool(entry.get("calibrated")),
            "recall": _float_or_none(entry.get("recall")),
        }
        for name, entry in checks.items()
        if isinstance(entry, dict)
    }
    uncalibrated_checks = sorted(
        name for name, entry in fixture_checks.items() if not entry["calibrated"]
    )
    return {
        "available": bool(calibration.get("available")),
        "source": calibration.get("path"),
        "generated": calibration.get("generated"),
        "n_deterministic": calibration.get("n_deterministic"),
        "checks": fixture_checks,
        "n_checks": len(fixture_checks),
        "n_calibrated": sum(
            1 for entry in fixture_checks.values() if entry["calibrated"]
        ),
        "uncalibrated_checks": uncalibrated_checks,
        "by_code": by_code,
        "unvalidated_codes": unvalidated,
        "observed_checks_calibrated": not unvalidated,
        "clean_copy_false_positives": recall.get("clean_copy_false_positives") or {},
        "clean_copy_available": recall.get("clean_findings_available"),
        "recall_source": recall.get("path"),
        "recall_n_caught": recall.get("n_caught"),
        "recall_n_deterministic": recall.get("n_deterministic"),
    }


def _float_or_none(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


#: Phase 1e section 1 owner-approved facts counted from findings.  Each is
#: produced by exactly one check module; finalize only maps "a finding of this
#: code exists" to the fail_closed flag release.py reads.
FAIL_CLOSED_FINDING_CODES: tuple[str, ...] = (
    "assistant_text",
    "abstract_missing_primary_result",
    "count_as_decimal",
    "code_identifier_in_prose",
    "citation_outside_bibliography",
    "figure_metadata_missing",
    "figure_not_rendered",
    "required_display_missing",
    # Phase 1f: promoted after 0 production FPs and production-path mutation
    # recall 1.0 (harness caption_names_undrawn_element row); the observed
    # finding must set fail_closed here or release.py's promotion is cosmetic.
    "figure_caption_encoding_mismatch",
    # Phase 1g section 1 observed facts (2026-11-04).  A producer finding with
    # one of these codes sets its flag.  The flags are recorded and reported;
    # they block only after the owner's measurement rule is met and the code is
    # moved out of OBSERVED_ONLY_FACT_CODES (and added to
    # release.APPROVED_FAIL_CLOSED_ON).  spec_variable_substituted is not here:
    # it stops the run at ENGINEERING, before finalize.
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
    "citation_subject_missing",
    # Q27 figure findings: observed and reported until their measurement rule is
    # met (Phase 1f left them unreported).
    "figure_font_too_small",
    "figure_raw_code",
    "figure_numbering",
    "figure_uncited",
    "figure_degenerate",
    "figure_duplicate",
    # Phase 1h section 1: three new OBSERVED facts (recorded and reported,
    # non-blocking until the measurement rule is met).
    "display_note_false",
    "display_number_conflict",
    "figure_data_clipped",
    # Phase 1i section 1: five new OBSERVED facts plus two PENDING facts
    # (recorded, reported, non-blocking until measured). The producers live in
    # src.released_facts (observed) and src.figure_checks (figure side).
    "raw_identifier_in_prose",
    "number_unit_mismatch",
    "key_role_mismatch",
    "claim_number_conflict",
    "estimator_disagreement",
    "figure_label_collision",
    "figure_encoding_conflict",
    # Phase 1j WP3: the fact-sheet role check (observed).
    "fact_role_mismatch",
)

#: Facts that are recorded in fail_closed but do NOT block the release until
#: the owner's measurement rule is met (0 labelled production false positives
#: and production-path mutation recall 1.0 with 0 probe blocks).  Moving a code
#: out of this tuple and adding it to release.APPROVED_FAIL_CLOSED_ON is the
#: one-edit promotion.
#: Promoted to blocking on 2026-11-04 after the section-1 rule was met on the
#: Phase 1f evidence (0 labelled production FPs, mutation recall 1.0 on clean/
#: constructed bases, 0 probe blocks): table_overflow, table_text_mismatch,
#: impossible_value, display_claim_false, figure_audit_incomplete,
#: threshold_mismatch, number_spacing, software_version_mismatch, figure_duplicate.
OBSERVED_ONLY_FACT_CODES: tuple[str, ...] = (
    "identifier_in_display",
    "pipeline_vocabulary",
    # Phase 1j WP2: citation_subject_missing promoted to blocking (LaTeX
    # sentence check; measured on the 21 released 1i batch papers in
    # runs/phase1j_sentence_replay.md) -- moved to release.PHASE1J_PROMOTED_FAIL_CLOSED.
    "figure_font_too_small",
    "figure_raw_code",
    "figure_numbering",
    "figure_uncited",
    "figure_degenerate",
    # Phase 1h section 1: observed only (never blocking until measured).
    "display_note_false",
    "display_number_conflict",
    "figure_data_clipped",
    # Phase 1i section 1: observed/pending only (never blocking until measured).
    "raw_identifier_in_prose",
    "number_unit_mismatch",
    "key_role_mismatch",
    "claim_number_conflict",
    "estimator_disagreement",
    "figure_label_collision",
    "figure_encoding_conflict",
    # Phase 1j WP3: the fact-sheet role check (observed).
    "fact_role_mismatch",
)


def _flag_findings(findings: list[dict], fail_closed: dict) -> dict:
    """Set fail_closed[code] for every approved fact code that was observed."""
    observed = {
        str(finding.get("code") or "")
        for finding in findings
        if str(finding.get("severity") or "") in ("error", "critical", "major")
    }
    for code in FAIL_CLOSED_FINDING_CODES:
        if code in observed:
            fail_closed[code] = True
        fail_closed.setdefault(code, False)
    return fail_closed


def _collect_primary_analysis(output_dir: str, results: dict) -> dict:
    """Phase 1e section 2.2: the locked spec's primary analysis, or a fallback.

    The spec (research_spec.json) declares primary_analysis: {method,
    result_keys, require_no_error, estimator_requirement}.  When the spec has
    no such field (an older checkpoint) this returns declared=False and the
    Phase 1b heuristic in the orchestrator keeps deciding; it never invents a
    failure.
    """
    spec = _read_json(os.path.join(output_dir, "research_spec.json"))
    # Phase 1i round-1 fix: the ITR record contract runs here too, so the
    # primary-analysis fact sees the declared M6 keys even if an earlier seam
    # was skipped (finalize runs after every other reader). Idempotent.
    try:
        from src.itr_contract import ensure_itr_contract

        ensure_itr_contract(results, spec if isinstance(spec, dict) else {}, output_dir=output_dir)
    except Exception:  # noqa: BLE001 - the check itself reports the miss
        pass
    try:
        from src.release import primary_analysis_status
    except ImportError as exc:  # pragma: no cover - release.py always ships
        return {
            "declared": False,
            "failed": False,
            "error": "release module unavailable: " + type(exc).__name__,
        }
    return primary_analysis_status(spec if isinstance(spec, dict) else {}, results)


def _spec_for_checks(output_dir: str, ctx: Any) -> dict:
    """The locked spec: the run artifact first, the context second."""
    spec = _read_json(os.path.join(output_dir, "research_spec.json"))
    if isinstance(spec, dict) and spec:
        return spec
    spec = getattr(ctx, "research_spec", None)
    return spec if isinstance(spec, dict) else {}


def _collect_figure_pdf_checks(
    output_dir: str,
    spec: dict | None,
    *,
    include_required_displays: bool = True,
) -> tuple[list[dict], Optional[str], Optional[str]]:
    """(findings, unavailable, error) from the PDF-level display checks.

    The displays track owns src.figure_checks; src.pdf_integrity owns the
    guarded fallback.  A missing PDF is recorded as unavailable (an unknown,
    not a clean result) only when the run has a paper at all.
    """
    if not os.path.exists(os.path.join(output_dir, "paper.pdf")):
        return [], "paper.pdf (figure checks need the compiled PDF)", None
    findings: list[dict] = []
    unavailable: Optional[str] = None
    # Phase 1e interface: the displays track's src.figure_checks owns the
    # PDF-level figure facts.  Prefer it; the pdf_integrity fallback runs only
    # when the module is absent or cannot run.  Non-approved section 3.5 codes
    # are recorded as findings (advisory; release.py only maps the approved
    # facts).
    raw: Any = None
    try:
        from src.figure_checks import run_figure_checks as displays_figure_checks
    except Exception:  # noqa: BLE001 - displays track absent: use the fallback
        displays_figure_checks = None  # type: ignore[assignment]
    if displays_figure_checks is not None:
        pdf_path = os.path.join(output_dir, "paper.pdf")
        try:
            raw = displays_figure_checks(output_dir, spec=spec, pdf_path=pdf_path)
        except TypeError:
            try:
                raw = displays_figure_checks(output_dir)
            except Exception as exc:  # noqa: BLE001 - fallback records the error
                raw = None
                unavailable = (
                    "src.figure_checks.run_figure_checks raised: "
                    + type(exc).__name__
                    + ": "
                    + str(exc)
                )
        except Exception as exc:  # noqa: BLE001 - fallback records the error
            raw = None
            unavailable = (
                "src.figure_checks.run_figure_checks raised: "
                + type(exc).__name__
                + ": "
                + str(exc)
            )
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            findings.append(
                {
                    "code": str(item.get("code") or "unspecified"),
                    "severity": str(item.get("severity") or "error"),
                    "message": str(item.get("detail") or item.get("message") or ""),
                    "where": (
                        "paper.pdf p." + str(item.get("page"))
                        if item.get("page")
                        else "paper.pdf"
                    ),
                    "snippet": str(item.get("detail") or "")[:240],
                    "source": "figure_checks",
                    "fail_closed": bool(item.get("fail_closed", True)),
                }
            )
    else:
        try:
            from src.pdf_integrity import run_pdf_figure_checks
        except ImportError:
            return [], "src.figure_checks and src.pdf_integrity unavailable", None
        try:
            payload = run_pdf_figure_checks(
                output_dir,
                spec=spec,
                include_required_displays=include_required_displays,
            )
        except Exception as exc:  # noqa: BLE001 - a check error is recorded
            return [], None, type(exc).__name__ + ": " + str(exc)
        for item in payload.get("findings") or []:
            if not isinstance(item, dict):
                continue
            findings.append(
                {
                    "code": str(item.get("code") or "unspecified"),
                    "severity": str(item.get("severity") or "error"),
                    "message": str(item.get("detail") or item.get("message") or ""),
                    "where": (
                        "paper.pdf p." + str(item.get("page"))
                        if item.get("page")
                        else "paper.pdf"
                    ),
                    "snippet": str(item.get("detail") or "")[:240],
                    "source": "pdf_integrity",
                    "fail_closed": bool(item.get("fail_closed", True)),
                }
            )
        unavailable = payload.get("unavailable")
    return findings, unavailable, None


#: Primary-result selector for the deterministic abstract fallback (section
#: 2.3 / section 1 decision 1): estimate, interval bounds and n are read from
#: the run's own numbers keys, never typed.
_ABSTRACT_ESTIMATE_MARKERS: tuple[str, ...] = (
    "estimate",
    "ate",
    "att",
    "atc",
    "point_estimate",
    "coef",
    "beta",
    "policy_value",
    "value_gain",
    "gain",
    "auc",
    "accuracy",
    "f1",
    "loading",
    "effect",
    "difference",
)
_ABSTRACT_INTERVAL_HINTS: tuple[str, ...] = (
    "ci_lower",
    "ci_upper",
    "ci_low",
    "ci_high",
    "conf_int_lower",
    "conf_int_upper",
    "lower",
    "upper",
)
_ABSTRACT_N_MARKERS: tuple[str, ...] = ("n", "n_total", "n_analytic", "sample_size")


def _numbers_tex_entries(output_dir: str) -> list[dict]:
    """(key, rendered) for every numbers.tex definition, in file order."""
    text = _read_text(os.path.join(output_dir, "numbers.tex")) or ""
    entries: list[dict] = []
    pending_source = ""
    for line in text.splitlines():
        comment = re.match(r"^% (?P<source>.+?)  \[[a-z_]+\]  \(", line)
        if comment:
            pending_source = comment.group("source").strip()
            continue
        macro = re.match(
            r"^\\expandafter\\newcommand\\csname num@(?P<key>.+?)\\endcsname"
            r"\{(?P<rendered>.*)\}$",
            line,
        )
        if macro:
            entries.append(
                {
                    "key": macro.group("key"),
                    "source": pending_source,
                    "rendered": macro.group("rendered"),
                }
            )
    return entries


def _primary_number_keys(entries: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """(estimate keys, interval-lower keys, interval-upper keys) from numbers.tex."""
    estimates: list[str] = []
    lowers: list[str] = []
    uppers: list[str] = []
    def has_token(text: str, token: str) -> bool:
        return bool(re.search(r"(^|[._-])" + re.escape(token) + r"($|[._-])", text))

    for entry in entries:
        leaf = str(entry["key"]).lower()
        if any(has_token(leaf, hint) for hint in _ABSTRACT_INTERVAL_HINTS):
            if "lower" in leaf or "low" in leaf or leaf.endswith("_lo"):
                lowers.append(entry["key"])
            elif "upper" in leaf or "high" in leaf or leaf.endswith("_hi"):
                uppers.append(entry["key"])
            continue
        if any(has_token(leaf, marker) for marker in _ABSTRACT_ESTIMATE_MARKERS):
            estimates.append(entry["key"])
    return estimates, lowers, uppers


def _abstract_span(tex: str) -> Optional[tuple[int, int]]:
    """(content_start, content_end) of the abstract, env or command form.

    The APA journal template writes \abstract{...} (one balanced-brace
    argument) while the acmart template uses an abstract environment; both are
    supported, and the brace walk is what keeps a \val{...} argument inside
    the abstract from ending it early.
    """
    environment = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex or "", re.DOTALL
    )
    if environment is not None:
        return environment.start(1), environment.end(1)
    command = re.search(r"\\abstract\s*\{", tex or "")
    if command is None:
        return None
    index = command.end() - 1
    depth = 0
    position = index
    while position < len(tex):
        character = tex[position]
        if character == "\\":
            position += 2
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return index + 1, position
        position += 1
    return None


def _ensure_abstract_primary_result(
    tex: str, output_dir: str, log: LogFn
) -> tuple[str, dict]:
    """section 2.3 / section 1 decision 1: never delete the primary-result sentence.

    If the Writer's abstract states no primary estimate and interval from the
    run's own keys, insert ONE deterministic sentence built from those keys
    (estimate, interval, n when available) and log it.  This is not a model
    rewrite: it cannot change a claim or a number.  If the keys do not exist,
    nothing is inserted and the check battery reports
    abstract_missing_primary_result (fail-closed).
    """
    record: dict[str, Any] = {"inserted": False, "reason": "", "sentence": "", "key": {}}
    span = _abstract_span(tex)
    if span is None:
        record["reason"] = "no abstract environment or command"
        return tex, record
    body = tex[span[0]: span[1]]
    present = {
        match.group(1).strip()
        for match in re.finditer(r"\\val\s*\{([^{}]*)\}", body)
    }
    entries = _numbers_tex_entries(output_dir)
    estimates, lowers, uppers = _primary_number_keys(entries)
    # section 1 decision 1: the fallback sentence is built from the PRIMARY
    # estimate's keys.  When the locked spec declares them, those keys win
    # over the numbers.tex heuristic (the heuristic can name an attrition
    # comparison ATE, which is not the primary estimand).
    spec = _read_json(os.path.join(output_dir, "research_spec.json"))
    declaration = (
        spec.get("primary_analysis") if isinstance(spec, dict) else None
    )
    if isinstance(declaration, dict):
        declared = declaration.get("result_keys") or []
        if isinstance(declared, str):
            declared = [declared]
        declared = [str(key).replace("results.", "", 1) for key in declared]
        spec_estimates = [
            key
            for key in declared
            if not re.search(r"(^|[._])(ci|interval|lower|upper)([._]|$)", key.lower())
        ]
        spec_lowers = [
            key for key in declared
            if re.search(r"(ci_lower|ci_low|conf_int_lower|_lower$|_lo$)", key.lower())
        ]
        spec_uppers = [
            key for key in declared
            if re.search(r"(ci_upper|ci_high|conf_int_upper|_upper$|_hi$)", key.lower())
        ]
        if spec_estimates:
            estimates = spec_estimates + estimates
        if spec_lowers:
            lowers = spec_lowers + lowers
        if spec_uppers:
            uppers = spec_uppers + uppers
    estimate = next((key for key in estimates if key in present), None)
    lower = next((key for key in lowers if key in present), None)
    upper = next((key for key in uppers if key in present), None)
    if estimate and (lower or upper):
        record["reason"] = "the abstract already states the primary estimate and interval"
        return tex, record
    estimate = estimates[0] if estimates else ""
    lower = lowers[0] if lowers else ""
    upper = uppers[0] if uppers else ""
    # Resolve every candidate against the keys numbers.tex actually defines:
    # spec result_keys are relative to results.json ("estimates.M1.ate")
    # while the macro keys carry the artifact root ("results.estimates...").
    available_keys = {str(entry["key"]): str(entry["key"]) for entry in entries}

    def resolve_key(candidate: str) -> str:
        if not candidate:
            return ""
        if candidate in available_keys:
            return candidate
        for key in available_keys:
            if key.endswith("." + candidate) or candidate.endswith("." + key):
                return key
        return ""

    estimate = resolve_key(estimate or "")
    lower = resolve_key(lower or "")
    upper = resolve_key(upper or "")
    if not estimate and not (lower and upper):
        record["reason"] = (
            "no primary estimate/interval keys exist in numbers.tex; the "
            "abstract fallback cannot be built"
        )
        return tex, record
    sample_key = ""
    for entry in entries:
        leaf = str(entry["key"]).lower()
        if (
            leaf == "n"
            or leaf.endswith(".n")
            or leaf.endswith("_n")
            or leaf.endswith(("n_total", "n_analytic", "sample_size"))
        ):
            sample_key = entry["key"]
            break
    parts: list[str] = []
    if estimate and lower and upper:
        parts.append(
            "The primary estimate is \\val{"
            + estimate
            + "} (95\\% CI [\\val{"
            + lower
            + "}, \\val{"
            + upper
            + "}])."
        )
    elif estimate:
        parts.append("The primary estimate is \\val{" + estimate + "}.")
    else:
        parts.append(
            "The primary interval is [\\val{"
            + lower
            + "}, \\val{"
            + upper
            + "}]."
        )
    if sample_key:
        parts.append("The analysis sample is \\val{" + sample_key + "}.")
    sentence = " ".join(parts)
    new_body = body.rstrip() + "\n\n" + sentence + "\n"
    tex = tex[: span[0]] + new_body + tex[span[1]:]
    record.update(
        {
            "inserted": True,
            "reason": (
                "the Writer statement could not be kept; deterministic keys "
                "sentence inserted"
            ),
            "sentence": sentence,
            "key": {
                "estimate": estimate,
                "interval_lower": lower,
                "interval_upper": upper,
                "sample": sample_key,
            },
        }
    )
    log(
        "Finalize (b3): abstract primary-result sentence replaced "
        "deterministically from keys (section 2.3 fallback)"
    )
    return tex, record


def _results_with_sidecars(output_dir: str, results: dict) -> dict:
    """A results copy the displays track can plan from (sidecars + tables).

    The displays track plans from the run's own artifacts: it needs the parsed
    fig_*.json sidecars and the generated table file names, which are not in
    results.json.  Copies rather than mutates the caller's results.
    """
    enriched = dict(results or {})
    try:
        from src.itr_contract import contract_not_estimable
    except Exception:  # noqa: BLE001 - a missing contract leaves the old path
        contract_not_estimable = None  # type: ignore[assignment]
    recorded_not_estimable = (
        contract_not_estimable(results) if callable(contract_not_estimable) else {}
    )
    sidecars: list[dict] = []
    for path in sorted(Path(output_dir).glob("fig_*.json")):
        payload = _read_json(str(path))
        if not isinstance(payload, dict):
            continue
        # A sidecar with recorded=false carries no plot metadata (the
        # figure_metadata_missing fact owns it); it is not a certified
        # display the assembler may place.  1d placeholder sidecars would
        # otherwise be re-placed as if they were Phase 1e figures.
        if payload.get("recorded") is False:
            continue
        display_id = str(payload.get("id") or "").strip()
        if not display_id:
            stem = path.stem
            display_id = stem[4:] if stem.startswith("fig_") else stem
        if display_id in recorded_not_estimable:
            # Round nine (N10 Part 3 item 3): the contract recorded this display
            # as not estimable; its stale sidecar must not be re-placed or
            # fallback-cited by the assembler.
            continue
        sidecar = dict(payload)
        sidecar.setdefault("file", path.name)
        sidecar.setdefault("sidecar", path.name)
        sidecars.append(sidecar)
    tables: list[str] = []
    tables_dir = Path(output_dir) / "tables"
    if tables_dir.is_dir():
        tables = sorted(path.name for path in tables_dir.glob("*.tex"))
    enriched["figure_sidecars"] = sidecars
    enriched["tables_generated"] = tables
    return enriched


def _display_plan_for_assembly(
    spec: dict, results_with_sidecars: dict
) -> tuple[dict, list, dict]:
    """(assembler plan entries, required ids, full plan payload).

    The displays track's src.figure_contract.display_plan is authoritative:
    it returns required/present/missing ids and assembler-shaped entries.
    A missing displays module yields an empty plan (assembly still runs with
    the Writer's own floats stripped, so a run cannot ship double floats).
    """
    not_est_ids: set[str] = set()
    if isinstance(results_with_sidecars, dict):
        try:
            from src.itr_contract import contract_not_estimable as _cne_fin

            not_est_ids = {str(k) for k in _cne_fin(results_with_sidecars)}
        except Exception:  # noqa: BLE001
            not_est_ids = set()
    required: list = []
    if isinstance(spec, dict):
        for item in spec.get("required_displays") or spec.get("displays") or []:
            if isinstance(item, dict):
                if item.get("required", True) and item.get("id") and str(item["id"]) not in not_est_ids:
                    required.append(str(item["id"]))
            elif item and str(item) not in not_est_ids:
                required.append(str(item))
    payload: dict = {}
    try:
        from src.figure_contract import display_plan as contract_plan  # type: ignore
    except Exception:  # noqa: BLE001 - displays track may not have landed
        contract_plan = None  # type: ignore[assignment]
    if contract_plan is not None:
        try:
            built = contract_plan(spec, results_with_sidecars)
        except Exception:  # noqa: BLE001 - assembly must not abort
            built = None
        if isinstance(built, dict):
            payload = built
            entries = built.get("entries") or {}
            if not required:
                required = list(built.get("required") or [])
            return entries if isinstance(entries, dict) else {}, required, built
    return {}, required, payload


def _citation_unavailable_signal(detail: str) -> dict[str, Any]:
    """The blocking signal for a citation check that did not run (round three).

    One canonical code covers every way the step can fail to complete; the
    detail names the cause. A citation_fidelity.json left on disk by an earlier
    attempt is never evidence that THIS finalize call checked the paper.
    """
    return {
        "code": "citation_fidelity_judge_unavailable",
        "detail": detail,
        "fail_closed": True,
        "severity": "error",
    }


def _run_citation_fidelity(
    ctx: Any, config: dict, output_dir: str, results: dict, log: LogFn
) -> dict:
    """Phase 1e section 5.3: judge the citing sentences, rewrites inline.

    The literature track owns run_citation_fidelity.  Guarded: a missing
    module, a missing judge or an unreadable report is RECORDED, never fatal.
    The returned signals are mapped by _citation_fidelity_checks: a blocking
    signal (Phase 1j Part 3, owner-approved 2026-11-07: judge unavailable, more
    than 10% of judged calls unjudged, or a drop that could not be applied;
    round two, 2026-11-07: also a missing, unreadable or skipped report, which
    the reader maps onto judge_unavailable because the check did not run).

    Round three (2026-11-07, review): the step fails closed on EVERY path that
    did not complete. Whenever ran is not True -- the module failed to import,
    or run_citation_fidelity raised -- the record carries the blocking
    citation_fidelity_judge_unavailable signal, whatever citation_fidelity.json
    says. A resumed run can find an earlier attempt's clean report on disk; the
    reader would have called that report clean and released a paper this call
    never checked, so the disk report is reported and ignored.
    """
    record: dict[str, Any] = {"ran": False, "signals": []}
    report_path = Path(output_dir) / "citation_fidelity.json"
    try:
        from src.citation_fidelity import (
            citation_fidelity_findings,
            run_citation_fidelity,
        )
    except Exception as exc:  # noqa: BLE001 - literature track not present
        record["why"] = "src.citation_fidelity unavailable"
        record["error"] = type(exc).__name__ + ": " + str(exc)
        record["report_on_disk"] = report_path.exists()
        record["signals"] = [
            _citation_unavailable_signal(
                "src.citation_fidelity unavailable ("
                + type(exc).__name__
                + "): the citation check did not run"
            )
        ]
        log(
            "Finalize (b4): citation fidelity unavailable: "
            + str(record["error"])
        )
        return record
    try:
        fidelity = run_citation_fidelity(
            output_dir,
            results,
            config,
            None,
            run_guard=getattr(ctx, "run_guard", None),
        )
        record["ran"] = True
        record["report"] = fidelity
    except Exception as exc:  # noqa: BLE001 - a judge outage is recorded
        record["error"] = type(exc).__name__ + ": " + str(exc)
        log(
            "Finalize (b4): citation fidelity did not complete: "
            + str(record["error"])
        )
    if record["ran"]:
        try:
            signals = citation_fidelity_findings(output_dir)
        except Exception as exc:  # noqa: BLE001 - a reader failure must not release unchecked
            # Round two (owner-approved 2026-11-07): the reader itself failing
            # means the citation check did not run; fail closed with the same
            # canonical code instead of recording no signals (which released
            # the paper).
            signals = [
                _citation_unavailable_signal(
                    "the citation-fidelity reader failed ("
                    + type(exc).__name__
                    + "): the citation check could not be read"
                )
            ]
            record["signals_error"] = type(exc).__name__ + ": " + str(exc)
        record["signals"] = signals if isinstance(signals, list) else []
    else:
        # Round three (2026-11-07, review): the step did not complete in THIS
        # finalize call. Whatever an earlier attempt left on disk is not a
        # result for this call; ignoring the file is the whole point.
        record["report_on_disk"] = report_path.exists()
        record["report_on_disk_ignored"] = True
        record["signals"] = [
            _citation_unavailable_signal(
                "the citation check did not run to completion in this finalize call ("
                + str(record.get("error") or "run_citation_fidelity raised")
                + "); a citation_fidelity.json on disk, if any, belongs to an "
                "earlier attempt and was not used"
            )
        ]
    record["signals"] = (
        record["signals"] if isinstance(record["signals"], list) else []
    )
    if record["signals"]:
        log(
            "Finalize (b4): citation fidelity signals: "
            + ", ".join(
                str(signal.get("code") or "?")
                for signal in record["signals"][:8]
                if isinstance(signal, dict)
            )
        )
    # Round two (2026-11-07, review): the record is what the release path reads
    # at the call site (result["citation_fidelity"] -> _citation_fidelity_checks).
    # Without this return the signals were silently dropped and the Part 3
    # blocking rules never reached release; a round-two test caught it.
    return record

def _citation_fidelity_checks(
    signals: list[dict],
) -> tuple[list[dict], dict[str, bool]]:
    """Map the citation-fidelity reader's signals to checks findings and flags.

    Phase 1j Part 3 (owner-approved 2026-11-07): a signal can be blocking
    (fail_closed True: judge unavailable, more than 10% unjudged, a drop that
    could not be applied; round two adds a missing/unreadable/skipped report,
    mapped onto judge_unavailable) or advisory. A blocking signal becomes an error-level
    finding and sets its code in the finalize fail_closed dict, which
    release.decide_release reads against the canonical list; an advisory signal
    stays a warning finding and changes no flag.
    """
    findings: list[dict] = []
    flags: dict[str, bool] = {}
    for signal in signals:
        if not isinstance(signal, dict):
            continue
        code = str(signal.get("code") or "citation_fidelity")
        fail_closed = bool(signal.get("fail_closed"))
        findings.append(
            {
                "code": code,
                "severity": str(
                    signal.get("severity")
                    or ("error" if fail_closed else "warning")
                ),
                "message": str(
                    signal.get("detail") or signal.get("message") or ""
                ),
                "where": str(signal.get("where") or "paper.tex"),
                "snippet": str(signal.get("detail") or "")[:240],
                "source": "citation_fidelity",
            }
        )
        if fail_closed:
            flags[code] = True
    return findings, flags


def _citation_fidelity_signals(record: Any) -> list[dict]:
    """The citation signals the release path must see (round three, 2026-11-07).

    The call site used to read the record-or-empty-dict and take its signals; a
    missing record, a record without a signals list, or a record whose ran is
    not True therefore set no flag and released a paper unchecked. Now a record
    that did not complete in this finalize call always yields a blocking
    judge_unavailable signal (or keeps the blocking signal the step itself
    recorded). A complete record's own signals pass through.
    """
    if isinstance(record, dict) and isinstance(record.get("signals"), list):
        signals = list(record["signals"])
        if record.get("ran") is True:
            return signals
        if any(
            isinstance(signal, dict)
            and signal.get("code") == "citation_fidelity_judge_unavailable"
            and bool(signal.get("fail_closed"))
            for signal in signals
        ):
            return signals
        return [
            _citation_unavailable_signal(
                "the citation_fidelity record says the check did not run in "
                "this finalize call: the citation check did not run"
            )
        ] + signals
    if not isinstance(record, dict):
        detail = (
            "no citation_fidelity record reached the release path: the "
            "citation check did not run"
        )
    elif record.get("ran") is not True:
        detail = (
            "the citation_fidelity record says the check did not run: the "
            "citation check did not run"
        )
    else:
        detail = (
            "the citation_fidelity record carries no signal list: the "
            "citation check did not run"
        )
    return [_citation_unavailable_signal(detail)]

def _make_subset_rewriter(ctx: Any, config: dict, log: LogFn) -> tuple[Any, Any]:
    """(llm_call, judge_call) that rewrite ONE paragraph into the section 2.5 subset.

    Built lazily and model-agnostic: the Writer agent is the only model call
    path (BaseAgent.call_llm), the contract validates every candidate, and the
    judge runs at temperature 0.  A model that cannot be built is reported by
    the caller, not raised at import time.
    """
    from src.rewrite_contract import JUDGE_PROMPT

    def _writer() -> Any:
        from src.agents.writer import Writer

        return Writer(ctx, "writer", config)

    def llm_call(masked: str) -> str:
        writer = _writer()
        prompt = (
            "Rewrite ONE paragraph of a LaTeX manuscript so that it uses ONLY "
            r"this restricted subset: plain prose; \section/\subsection/"
            r"\subsubsection; \val{}, \ref{}, \label{} and citation "
            r"commands; inline and display math; \emph{}; and the placeholder "
            "lines [[FIGURE:<id>]] / [[TABLE:<id>]]. Delete any other LaTeX "
            "command or environment and keep the paragraph's meaning. Keep "
            "every placeholder of the form U+27E6nU+27E7 EXACTLY as written. "
            "Do not change a number, citation or claim. Return ONLY the "
            "rewritten paragraph.\n\nPARAGRAPH:\n" + masked
        )
        response = writer.call_llm(prompt, max_tokens=1200)
        return _clean_llm_rewrite(response)

    def judge_call(original: str, rewritten: str) -> str:
        writer = _writer()
        prompt = JUDGE_PROMPT.replace(
            "<<<ORIGINAL>>>", original
        ).replace("<<<REWRITTEN>>>", rewritten)
        return writer.call_llm(prompt, max_tokens=800, temperature_override=0)

    return llm_call, judge_call


def _unnest_float_environments(tex: str) -> tuple[str, int]:
    """Move a second float that the assembler inserted inside the first one out.

    With uncited displays the assembler's insertion point can land inside an
    already-inserted float's note paragraph, nesting a figure/table inside a
    figure/table; LaTeX then drops the inner float ("Float(s) lost") and the
    paper loses a display.  This deterministic host shim extracts a nested
    float block and appends it immediately after the enclosing block; a 1e
    Writer cites its displays, so the assembler should not nest them, but a
    live cell must never lose a figure to it.  The Lead's assembler can absorb
    the rule.
    """
    moved = 0
    for environment in ("figure", "table"):
        begin = r"\begin{" + environment + "}"
        end = r"\end{" + environment + "}"
        changed = True
        while changed:
            changed = False
            position = 0
            stack: list[int] = []
            inner_span: Optional[tuple[int, int, int]] = None
            while True:
                next_begin = tex.find(begin, position)
                next_end = tex.find(end, position)
                if next_begin < 0 and next_end < 0:
                    break
                if next_begin >= 0 and (next_end < 0 or next_begin < next_end):
                    if stack:
                        # The block that starts here nests; find its end with a
                        # small matching walk.
                        depth = 1
                        scan = next_begin + len(begin)
                        block_end = -1
                        while depth:
                            inner_begin = tex.find(begin, scan)
                            inner_end = tex.find(end, scan)
                            if inner_end < 0:
                                break
                            if inner_begin >= 0 and inner_begin < inner_end:
                                depth += 1
                                scan = inner_begin + len(begin)
                            else:
                                depth -= 1
                                scan = inner_end + len(end)
                                block_end = scan
                        if block_end > 0:
                            inner_span = (next_begin, block_end, stack[-1])
                            break
                    stack.append(next_begin)
                    position = next_begin + len(begin)
                else:
                    if stack:
                        stack.pop()
                    position = next_end + len(end)
            if inner_span is None:
                break
            inner_start, inner_end_pos, outer_start = inner_span
            inner_block = tex[inner_start:inner_end_pos]
            # Find the enclosing block end from outer_start.
            depth = 0
            scan = outer_start
            outer_end = -1
            while True:
                next_begin = tex.find(begin, scan)
                next_end = tex.find(end, scan)
                if next_end < 0:
                    break
                if next_begin >= 0 and next_begin < next_end:
                    depth += 1
                    scan = next_begin + len(begin)
                else:
                    depth -= 1
                    scan = next_end + len(end)
                    if depth == 0:
                        outer_end = scan
                        break
            if outer_end <= inner_end_pos:
                break
            tex = tex[:inner_start] + tex[inner_end_pos:outer_end] + "\n" + inner_block + tex[outer_end:]
            moved += 1
            changed = True
    return tex, moved


def _strip_model_floats(tex: str) -> tuple[str, int]:
    """Remove Writer-typed figure/table environments before assembly.

    Section 2.5 makes the Writer emit [[FIGURE:<id>]] / [[TABLE:<id>]]
    placeholders instead of float environments; the assembler places the
    generated displays from the artifacts.  An old Writer output (or a model
    that ignored the subset) may still contain model-typed floats.  Leaving
    them in makes the assembler extract and re-place them, which can splice a
    float into a cross-reference argument and corrupt the source.  Removing
    them here is deterministic; the artifacts still supply every display.
    """
    stripped = 0
    for pattern in (
        re.compile(r"\s*\\begin\{figure\*?\}.*?\\end\{figure\*?\}\s*", re.DOTALL),
        re.compile(r"\s*\\begin\{table\*?\}.*?\\end\{table\*?\}\s*", re.DOTALL),
    ):
        tex, n = pattern.subn("\n", tex)
        stripped += n
    return tex, stripped


_WRITER_TEXT_SCRIPT_RE = re.compile(
    r"\\text(super|sub)script\s*\{([^{}\n]{1,40})\}"
)
_WRITER_MATH_ENV_TAG_RE = re.compile(
    r"\\(?P<kind>begin|end)[ \t]*\{[ \t]*(?P<env>displaymath|equation\*?|align\*?|gather\*?|multline\*?|math)[ \t]*\}"
)


def _math_mask_ignoring_comments(tex: str) -> list[bool]:
    """Boolean mask of math-mode character offsets, ignoring % comments and \\$."""
    n = len(tex)
    mask = [False] * n
    clean_chars = list(tex)
    in_inline = False
    in_display_dollar = False
    in_paren = False
    in_bracket = False
    i = 0
    while i < n:
        ch = tex[i]
        if ch == "\\":
            nxt = tex[i + 1 : i + 2]
            if nxt == "(":
                in_paren = True
                mask[i] = True
                if i + 1 < n:
                    mask[i + 1] = True
                i += 2
                continue
            if nxt == ")":
                mask[i] = True
                if i + 1 < n:
                    mask[i + 1] = True
                in_paren = False
                i += 2
                continue
            if nxt == "[":
                in_bracket = True
                mask[i] = True
                if i + 1 < n:
                    mask[i + 1] = True
                i += 2
                continue
            if nxt == "]":
                mask[i] = True
                if i + 1 < n:
                    mask[i + 1] = True
                in_bracket = False
                i += 2
                continue
            if nxt in ("$", "%", "\\"):
                active = in_inline or in_display_dollar or in_paren or in_bracket
                mask[i] = active
                if i + 1 < n:
                    mask[i + 1] = active
                i += 2
                continue
        if ch == "%":
            end_nl = tex.find("\n", i)
            stop = n if end_nl == -1 else end_nl
            for j in range(i, stop):
                clean_chars[j] = " "
            i = n if end_nl == -1 else end_nl + 1
            continue
        if ch == "$":
            if i + 1 < n and tex[i + 1] == "$":
                if not in_display_dollar:
                    in_display_dollar = True
                    mask[i] = True
                    mask[i + 1] = True
                else:
                    mask[i] = True
                    mask[i + 1] = True
                    in_display_dollar = False
                i += 2
                continue
            if not in_display_dollar:
                if not in_inline:
                    in_inline = True
                    mask[i] = True
                else:
                    mask[i] = True
                    in_inline = False
                i += 1
                continue
        mask[i] = in_inline or in_display_dollar or in_paren or in_bracket
        i += 1
    clean = "".join(clean_chars)
    if "\\begin" in clean and "\\end" in clean:
        env_stack: list[tuple[str, int]] = []
        env_diff = [0] * (n + 1)
        has_env_span = False
        for m_tag in _WRITER_MATH_ENV_TAG_RE.finditer(clean):
            env_name = m_tag.group("env")
            if m_tag.group("kind") == "begin":
                env_stack.append((env_name, m_tag.start()))
            else:
                for k in range(len(env_stack) - 1, -1, -1):
                    if env_stack[k][0] == env_name:
                        _, env_start = env_stack[k]
                        del env_stack[k:]
                        env_diff[env_start] += 1
                        env_diff[m_tag.end()] -= 1
                        has_env_span = True
                        break
        if has_env_span:
            depth = 0
            for idx in range(n):
                depth += env_diff[idx]
                if depth > 0:
                    mask[idx] = True
    return mask


def _normalize_writer_text_scripts(body: str) -> tuple[str, int]:
    """Deterministically normalize \\textsuperscript / \\textsubscript to subset math."""
    if "\\textsuperscript" not in body and "\\textsubscript" not in body:
        return body, 0
    in_math = _math_mask_ignoring_comments(body)
    pieces: list[str] = []
    last = 0
    count = 0
    for m in _WRITER_TEXT_SCRIPT_RE.finditer(body):
        start, end = m.span()
        kind = m.group(1)
        arg = m.group(2).strip()
        if not arg or any(ch in arg for ch in ("\\", "_", "^", "%", "&", "#", "$")):
            continue
        op = "^" if kind == "super" else "_"
        safe_arg = re.sub(r"\s+", "~", arg)
        inner = f"{op}{{{safe_arg}}}"
        repl = inner if (start < len(in_math) and in_math[start]) else f"${inner}$"
        pieces.append(body[last:start])
        pieces.append(repl)
        last = end
        count += 1
    if not count:
        return body, 0
    pieces.append(body[last:])
    return "".join(pieces), count


def _run_restricted_subset(
    ctx: Any, config: dict, output_dir: str, tex: str, log: LogFn
) -> tuple[str, dict, list[dict]]:
    """Phase 1e section 2.5: lint the Writer body before any compile.

    Only the BODY is linted: the journal template preamble legitimately uses
    hundreds of commands the Writer may not emit, so the check runs on the
    section bodies the assembler will re-assemble.  Violations are ADVISORY
    findings in the check battery (not owner-approved release facts); a
    paragraph is repaired ONLY under the section 2.4 contract, a failed repair
    keeps the original text and is recorded in unrepaired.  The compile itself
    remains the fail-closed signal for a malformed document
    (latex_errors_after_repair).
    """
    record: dict[str, Any] = {
        "ran": False,
        "defects": [],
        "repaired": [],
        "unrepaired": [],
        "n_bodies": 0,
    }
    findings: list[dict] = []
    try:
        from src.manuscript_linter import lint_and_repair_writer_subset
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal
        record["error"] = type(exc).__name__ + ": " + str(exc)
        return tex, record, findings
    try:
        from src.assembler import split_paper_tex
    except Exception as exc:  # noqa: BLE001 - no splitter: lint whole source
        split_paper_tex = None  # type: ignore[assignment]
        record["split_error"] = type(exc).__name__ + ": " + str(exc)
    bodies: list[str] = []
    if split_paper_tex is not None:
        try:
            _front, sections = split_paper_tex(tex)
            bodies = [str(section.get("body") or "") for section in sections]
        except Exception as exc:  # noqa: BLE001 - recorded, fall back to whole tex
            record["split_error"] = type(exc).__name__ + ": " + str(exc)
            bodies = []
    if not bodies:
        bodies = [tex]
    record["n_bodies"] = len(bodies)

    llm_call = None
    judge_call = None
    fcfg = _finalize_config(config)
    if fcfg.get("rewrite_sentences", True):
        try:
            llm_call, judge_call = _make_subset_rewriter(ctx, config, log)
        except Exception:  # noqa: BLE001 - repair is best effort
            llm_call = None
            judge_call = None

    new_tex = tex
    defects: list[dict] = []
    repaired: list[dict] = []
    unrepaired: list[dict] = []
    normalized_scripts_total = 0
    try:
        for index, body in enumerate(bodies):
            if not body.strip():
                continue
            orig_body = body
            norm_body, n_norm = _normalize_writer_text_scripts(orig_body)
            normalized_scripts_total += n_norm
            result = lint_and_repair_writer_subset(
                norm_body,
                llm_call=llm_call,
                judge_call=judge_call,
                max_paragraphs=int(fcfg.get("max_prose_edits", 40) or 8),
                log_path=os.path.join(output_dir, "rewrites.json"),
            )
            body_defects = list(result.get("defects") or [])
            for defect in body_defects:
                defects.append(dict(defect, section=index))
            for entry in result.get("repaired") or []:
                repaired.append(dict(entry, section=index))
            for entry in result.get("unrepaired") or []:
                unrepaired.append(dict(entry, section=index))
            final_body = (
                str(result.get("tex") or norm_body)
                if result.get("changes")
                else norm_body
            )
            if final_body != orig_body:
                if bodies == [tex]:
                    new_tex = final_body
                else:
                    new_tex = new_tex.replace(orig_body, final_body, 1)
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal
        record["error"] = type(exc).__name__ + ": " + str(exc)
        return tex, record, findings

    record["ran"] = True
    record["normalized_text_scripts"] = normalized_scripts_total
    record["defects"] = defects
    record["repaired"] = repaired
    record["unrepaired"] = unrepaired
    for defect in defects:
        findings.append(
            {
                "code": "writer_latex_subset_violation",
                "severity": "warning",
                "message": str(defect.get("message") or ""),
                "where": str(defect.get("where") or "paper.tex"),
                "snippet": str(defect.get("command") or ""),
                "source": "manuscript_linter",
            }
        )
    if defects:
        log(
            "Finalize (a0): Writer LaTeX subset: "
            + str(len(defects))
            + " violation(s), "
            + str(len(repaired))
            + " paragraph(s) repaired, "
            + str(len(unrepaired))
            + " unrepaired"
        )
    return new_tex, record, findings


def _run_apa_tables(
    ctx: Any, config: dict, output_dir: str, results: dict, data_report: dict, log: LogFn
) -> dict:
    """Phase 1e section 3.4: write tables/<display_id>.tex from the results.

    The displays track's src.tables.write_apa_tables fills every required
    table the run can produce; the assembler then places the files by display
    id (label tab:<id>).  Guarded: a missing module is recorded, never fatal.
    """
    try:
        from src.tables import write_apa_tables  # type: ignore
    except Exception as exc:  # noqa: BLE001 - table track not present yet
        return {
            "ran": False,
            "why": "src.tables.write_apa_tables unavailable",
            "error": type(exc).__name__ + ": " + str(exc),
        }
    spec = _spec_for_checks(output_dir, ctx)
    v7_cfg = (config or {}).get("v7") if isinstance(config, dict) else {}
    df_cfg = (v7_cfg or {}).get("display_first") if isinstance(v7_cfg, dict) else {}
    preserve_prewrite = bool(
        isinstance(v7_cfg, dict)
        and v7_cfg.get("enabled")
        and isinstance(df_cfg, dict)
        and df_cfg.get("enabled")
    )
    prewrite_snap: dict[str, Any] = {}
    if preserve_prewrite:
        try:
            from src.display_subgraph import snapshot_verified_table_records

            prewrite_snap = snapshot_verified_table_records(output_dir)
        except Exception:  # noqa: BLE001
            prewrite_snap = {}
    try:
        record = write_apa_tables(
            spec, results, output_dir, data_report=data_report
        )
    except TypeError:
        try:
            record = write_apa_tables(spec, results, output_dir)
        except Exception as exc:  # noqa: BLE001 - recorded, never fatal
            return {"ran": False, "error": type(exc).__name__ + ": " + str(exc)}
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal
        return {"ran": False, "error": type(exc).__name__ + ": " + str(exc)}
    payload = record if isinstance(record, dict) else {"record": record}
    if preserve_prewrite and prewrite_snap:
        try:
            from src.display_subgraph import preserve_pre_write_table_layouts

            restored = preserve_pre_write_table_layouts(output_dir, prewrite_snap)
            if restored:
                payload["pre_write_layouts_preserved"] = restored
                log(
                    "Finalize (a1): preserved Display-First verified layouts for: "
                    + ", ".join(restored)
                )
        except Exception:  # noqa: BLE001
            pass
    payload.setdefault("ran", True)
    log(
        "Finalize (a1): APA tables: "
        + str(payload.get("n_written", payload.get("written", "?")))
        + " table file(s)"
    )
    return payload


def _normalise_apa_table_floats(tex: str) -> tuple[str, int]:
    r"""Make the assembler's table floats compile with the apa7 class.

    The assembler writes the APA note as a minipage inside the table float.
    apa7's endfloat machinery closes the float box incorrectly when a
    minipage is present (a real compile failure: "minipage ... ended by
    \end{table}", "Not in outer par mode"), while the threeparttable +
    tablenotes form compiles cleanly and is the form the released Phase 1d
    tables use.  This deterministic host/class shim converts the assembler's
    table-note paragraph into that form; figures are left alone.  The Lead's
    assembler can absorb this rule; finalize keeps it so a smoke cell never
    dies on a table float.
    """
    changed = 0
    pattern = re.compile(r"\\begin\{table\}.*?\\end\{table\}", re.DOTALL)
    note_pattern = re.compile(
        r"\\par\\medskip\\noindent\\begin\{minipage\}\{\\linewidth\}"
        r"\\footnotesize(.*?)\\end\{minipage\}",
        re.DOTALL,
    )

    def fix(block_match: re.Match[str]) -> str:
        nonlocal changed
        block = block_match.group(0)
        note = note_pattern.search(block)
        if note is None or r"\begin{tabular}" not in block:
            return block
        body = note.group(1).strip()
        replacement = (
            "\\begin{tablenotes}\n\\footnotesize\n\\item " + body
            + "\n\\end{tablenotes}\n\\end{threeparttable}"
        )
        block = block.replace(note.group(0), replacement, 1)
        block = block.replace(
            "\\begin{tabular}", "\\begin{threeparttable}\n\\begin{tabular}", 1
        )
        changed += 1
        return block

    return pattern.sub(fix, tex), changed


def _run_assembler(
    ctx: Any, config: dict, output_dir: str, results: dict, log: LogFn
) -> dict:
    """Phase 1e section 2.5: deterministic re-assembly of the Writer output."""
    fcfg = (config or {}).get("verification") or {}
    if not ((fcfg.get("assembler") or {}).get("enabled", False)):
        return {"ran": False, "why": "verification.assembler.enabled is false"}
    try:
        from src.assembler import reassemble_paper
    except Exception as exc:  # noqa: BLE001 - recorded, finalize continues
        return {"ran": False, "error": type(exc).__name__ + ": " + str(exc)}
    tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
    if not tex:
        return {"ran": False, "why": "paper.tex is empty"}
    # The template is the run's own venue template (APA 7 journal by default);
    # config names it, never this module.
    journal_cfg = (config or {}).get("journal") or {}
    template_rel = str(
        journal_cfg.get("paper_template_journal")
        or "templates/paper_template_journal.tex"
    )
    template_path = _repo_path(template_rel)
    template = _read_text(template_path)
    if not template:
        return {"ran": False, "why": "template not found: " + template_path}
    spec = _spec_for_checks(output_dir, ctx)
    tex, n_model_floats = _strip_model_floats(tex)
    # (a2.0) Phase 1e section 2.5: reject non-subset LaTeX BEFORE compiling and
    # regenerate offending paragraphs under the section 2.4 contract.
    tex, subset_record, subset_findings = _run_restricted_subset(
        ctx, config, output_dir, tex, log
    )
    findings: list[dict] = list(subset_findings)
    results_with_sidecars = _results_with_sidecars(output_dir, results)
    # Phase 1e section 3.1 yield safety net: the displays track can generate a
    # missing required display deterministically from the run's results, so a
    # missed Analyst plot call blocks the batch only when the data cannot
    # produce the display.  Guarded: a displays module without the helper is a
    # no-op, never a crash.
    display_fallback: list = []
    try:
        from src.figure_contract import generate_missing_displays  # type: ignore
    except Exception:  # noqa: BLE001 - displays track has not landed the hook
        generate_missing_displays = None  # type: ignore[assignment]
    if generate_missing_displays is not None:
        try:
            generated = generate_missing_displays(
                spec, results_with_sidecars, output_dir
            )
        except Exception as exc:  # noqa: BLE001 - never fatal
            display_fallback = [
                {
                    "error": type(exc).__name__ + ": " + str(exc),
                    "generated": False,
                }
            ]
        else:
            display_fallback = generated if isinstance(generated, list) else []
        # Re-scan: the hook writes the sidecar/graphic files the plan reads.
        results_with_sidecars = _results_with_sidecars(output_dir, results)
    plan, required, plan_payload = _display_plan_for_assembly(
        spec, results_with_sidecars
    )
    try:
        assembled, report = reassemble_paper(
            template=template,
            paper_tex=tex,
            results=results_with_sidecars,
            output_dir=output_dir,
            display_plan=plan,
            required_displays=required,
            # Phase 1j batch 56a-2b (the review's M2): the run's dataset, for
            # the words of the sentences above the displays.
            dataset_name=spec.get("dataset"),
            authors=((config or {}).get("paper") or {}).get("authors"),
        )
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal
        return {"ran": False, "error": type(exc).__name__ + ": " + str(exc)}
    if not assembled:
        return {"ran": False, "why": "assembler returned an empty document"}
    assembled, n_unnested = _unnest_float_environments(assembled)
    if n_unnested:
        log(
            "Finalize (a2): moved "
            + str(n_unnested)
            + " float(s) out of a nested float before compile"
        )
    # Host guard: the assembler injects \usepackage{placeins} for
    # \FloatBarrier; a TeX installation without placeins (this host) would
    # fail the release compile on a missing package.  Load it when present and
    # fall back to a deterministic paragraph break when it is not.
    assembled, n_table_notes = _normalise_apa_table_floats(assembled)
    if n_table_notes:
        pass
    if r"\usepackage{placeins}" in assembled:
        assembled = assembled.replace(
            r"\usepackage{placeins}",
            r"\IfFileExists{placeins.sty}{\usepackage{placeins}}"
            r"{\providecommand{\FloatBarrier}{\par}}",
            1,
        )
    with open(os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8") as fh:
        fh.write(assembled)
    # Re-read and de-nest once more: the caption/table normalisers above run on
    # the assembled text and a float inserted inside another float's note is a
    # LaTeX "Float(s) lost" (the display would silently disappear).
    written = _read_text(os.path.join(output_dir, "paper.tex")) or ""
    written_fixed, n_nested_late = _unnest_float_environments(written)
    if n_nested_late:
        n_unnested += n_nested_late
        with open(os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8") as fh:
            fh.write(written_fixed)
        assembled = written_fixed
        log(
            "Finalize (a2): moved "
            + str(n_nested_late)
            + " nested float(s) after the caption/table normalisers"
        )
    # Phase 1h section 3 (J1/J19): the assembler does NOT produce
    # required_display_missing. Its presence list comes from sidecars/results,
    # and a manifest entry is not a figure; the one producer for this fact is
    # src.figure_checks.required_display_status, run on the released artifacts
    # after the compile (result["display_status"]). The plan/placement records
    # below stay as diagnostics only.
    placement = (report or {}).get("placement") or {}
    payload = {
        "ran": True,
        "warnings": (report or {}).get("warnings") or [],
        # Phase 1f section 5.2 (H3): the assembler's one-Limitations-section
        # enforcement record rides in finalize.json/run_status.
        "section_enforcement": (report or {}).get("section_enforcement") or {},
        "n_figures": (report or {}).get("n_figures"),
        "n_tables": (report or {}).get("n_tables"),
        "short_title": (report or {}).get("short_title"),
        "placement": placement,
        "display_plan": {
            "required": list(plan_payload.get("required") or []),
            "present": list(plan_payload.get("present") or []),
            "missing": list(plan_payload.get("missing") or []),
            "source": plan_payload.get("source"),
        },
        "display_fallback": display_fallback,
        "writer_subset": subset_record,
        "model_floats_stripped": n_model_floats,
        "floats_unnested": n_unnested,
        "table_float_notes_normalised": n_table_notes,
        "findings": findings,
    }
    log(
        "Finalize (a2): deterministic assembler: "
        + str(payload["n_figures"])
        + " figure(s), "
        + str(payload["n_tables"])
        + " table(s), short title "
        + repr(payload["short_title"])
        + (", " + str(len(findings)) + " display finding(s)" if findings else "")
    )
    return payload


_STYLE_CLAUSE_BREAK_RE = re.compile(
    r"[.;:!?]|--|,\s+(?:and|but|so|yet|while|whereas|leaving|yielding|producing|giving|which\s+(?:is|are|was|were))\b",
    re.IGNORECASE,
)
_STYLE_LOCAL_NEG_PREFIX_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|without|excluding|except(?:\s+for)?|"
    r"other\s+than|apart\s+from|aside\s+from|distinct\s+from|different\s+from|"
    r"rather\s+than|instead\s+of|as\s+opposed\s+to|outside(?:\s+of)?|unlike|"
    r"differ(?:s|ed|ing)?\s+from|contrasts?\s+with)\b",
    re.IGNORECASE,
)
_STYLE_LOCAL_NEG_PRED_RE = re.compile(
    r"^\s+(?:[A-Za-z-]+\s+){0,3}?(?:is|are|was|were|does|do|did|has|have|had|can|could|should|would|will)\s+not\b",
    re.IGNORECASE,
)
_STYLE_VAL_RE = re.compile(r"\\val\{([^{}]+)\}")


def _is_val_locally_negated(sentence: str, key: str) -> bool:
    """True when ``\\val{key}`` is governed by negation/exclusion in its local clause."""
    token = "\\val{" + key + "}"
    masked = _STYLE_VAL_RE.sub(lambda m: "x" * len(m.group(0)), sentence)
    masked = re.sub(r"\.(?=\d)", "d", masked)
    pos = sentence.find(token)
    while pos >= 0:
        win_start = max(0, pos - 75)
        prefix_masked = masked[win_start:pos]
        last_break = -1
        for brk in _STYLE_CLAUSE_BREAK_RE.finditer(prefix_masked):
            last_break = brk.end()
        local_prefix = sentence[win_start + last_break : pos] if last_break >= 0 else sentence[win_start:pos]
        if _STYLE_LOCAL_NEG_PREFIX_RE.search(local_prefix):
            return True
        local_after = sentence[pos + len(token) : pos + len(token) + 45]
        if _STYLE_LOCAL_NEG_PRED_RE.search(local_after):
            return True
        pos = sentence.find(token, pos + len(token))
    return False


def _style_rewrite_inverts_val_negation(before_text: str, after_text: str) -> list[str]:
    """Return ``\\val`` keys whose local negation in *before_text* vanished in *after_text*."""
    if "\\val{" not in before_text or "\\val{" not in after_text:
        return []
    try:
        from src.style_pass import sentence_spans as _sp_sentence_spans  # type: ignore

        before_sents = [s[2] for s in _sp_sentence_spans(before_text)] or [before_text]
        after_sents = [s[2] for s in _sp_sentence_spans(after_text)] or [after_text]
    except Exception:  # noqa: BLE001
        before_sents = [before_text]
        after_sents = [after_text]
    inverted: list[str] = []
    seen: set[str] = set()
    for b_sent in before_sents:
        for m in _STYLE_VAL_RE.finditer(b_sent):
            key = m.group(1).strip()
            if key in seen or not _is_val_locally_negated(b_sent, key):
                continue
            token = "\\val{" + key + "}"
            matching_after = [a_sent for a_sent in after_sents if token in a_sent]
            if matching_after and not any(_is_val_locally_negated(a_sent, key) for a_sent in matching_after):
                seen.add(key)
                inverted.append(key)
    return inverted


def _revert_negation_inverted_style_rewrites(
    output_dir: str,
    pre_style_tex: str,
    record: dict,
    log: LogFn,
) -> dict:
    """Deterministic post-style_pass guard preserving locked-\\val negation without touching frozen style_pass.py."""
    paper_path = os.path.join(output_dir, "paper.tex")
    post_tex = _read_text(paper_path) or ""
    if not pre_style_tex or not post_tex or post_tex == pre_style_tex:
        return record
    try:
        import difflib

        from src.style_pass import _normalise_paragraph as _sp_norm_para  # type: ignore
        from src.style_pass import sentence_spans as _sp_sentence_spans  # type: ignore
        from src.style_pass import split_tex_document as _sp_split_doc  # type: ignore
    except Exception:  # noqa: BLE001
        return record

    pre_doc = _sp_split_doc(pre_style_tex)
    pre_by_idx = {el.original_index: el.text for el in pre_doc.elements}
    pre_paras = pre_doc.paragraphs()
    pre_para_ord = {el.original_index: idx_p for idx_p, el in enumerate(pre_paras)}

    paragraphs = record.get("paragraphs") if isinstance(record.get("paragraphs"), list) else []
    para_by_eid: dict[int, dict] = {}
    for p_item in paragraphs:
        if isinstance(p_item, dict) and isinstance(p_item.get("element_index"), int):
            para_by_eid[p_item["element_index"]] = p_item

    tr_block = record.get("targeted_repair") if isinstance(record.get("targeted_repair"), dict) else {}
    tr_sents = tr_block.get("sentences") if isinstance(tr_block.get("sentences"), list) else []
    tr_patterns = tr_block.get("patterns") if isinstance(tr_block.get("patterns"), dict) else {}

    rolled_back_eids: set[int] = set()
    rollbacks: list[dict] = []
    working_tex = post_tex

    def _resolve_post_para(eid: int, hint_after: str, hint_before: str) -> Optional[str]:
        cur_doc = _sp_split_doc(working_tex)
        if (
            len(cur_doc.elements) == len(pre_doc.elements)
            and 0 <= eid < len(cur_doc.elements)
            and cur_doc.elements[eid].kind == "paragraph"
        ):
            return cur_doc.elements[eid].text
        cur_paras = cur_doc.paragraphs()
        if eid in pre_para_ord and len(cur_paras) == len(pre_paras):
            return cur_paras[pre_para_ord[eid]].text
        safe_hint_after = re.sub(r"\\[A-Za-z]+\*?\{[^{}]*$", "", str(hint_after or ""))
        after_norm = _fingerprint_normalise(safe_hint_after)
        if after_norm:
            for el in cur_paras:
                if after_norm in _fingerprint_normalise(el.text):
                    return el.text
        before_norm = _fingerprint_normalise(hint_before)
        best_text: Optional[str] = None
        best_ratio = 0.0
        for el in cur_paras:
            el_norm = _fingerprint_normalise(el.text)
            if not el_norm:
                continue
            for cand_norm in (before_norm, after_norm):
                if not cand_norm:
                    continue
                ratio = difflib.SequenceMatcher(None, cand_norm, el_norm).ratio()
                if ratio > best_ratio:
                    best_ratio, best_text = ratio, el.text
        return best_text if best_ratio >= 0.45 else None

    # 1. Check accepted paragraph-level rewrites (P0 -> P1).
    for eid, p_item in para_by_eid.items():
        if not p_item.get("accepted"):
            continue
        p0_raw = str(pre_by_idx.get(eid) or p_item.get("before") or "")
        p0_norm = _sp_norm_para(str(p_item.get("before") or p0_raw))
        p1_norm = _sp_norm_para(str(p_item.get("after") or ""))
        inv_keys = _style_rewrite_inverts_val_negation(p0_norm, p1_norm)
        if not inv_keys:
            continue
        p2 = _resolve_post_para(eid, p1_norm, p0_norm) or p1_norm
        if p2 and p2 in working_tex and p0_raw:
            working_tex = working_tex.replace(p2, p0_raw, 1)
            p_item["accepted"] = False
            p_item["after"] = p0_norm
            reasons = list(p_item.get("rejection_reasons") or [])
            reasons.append("finalize_negation_guard: dropped local negation on " + ", ".join(inv_keys))
            p_item["rejection_reasons"] = reasons
            record["n_rewrites_rejected_by_negation"] = _safe_int(record.get("n_rewrites_rejected_by_negation")) + 1
            rolled_back_eids.add(eid)
            rollbacks.append({"kind": "paragraph", "element_index": eid, "keys": inv_keys})

    # 2. Check accepted targeted_repair sentence/paragraph rewrites (P1 -> P2), using untruncated normalised paragraphs!
    for s_item in tr_sents:
        if not isinstance(s_item, dict) or not s_item.get("accepted"):
            continue
        eid = s_item.get("element_index")
        si = s_item.get("sentence_index")
        if not isinstance(eid, int):
            continue
        pats = [str(p) for p in (s_item.get("patterns") or [])]
        if eid in rolled_back_eids:
            s_item["accepted"] = False
            reasons = list(s_item.get("rejection_reasons") or [])
            reasons.append("finalize_negation_guard: parent paragraph rolled back")
            s_item["rejection_reasons"] = reasons
            for pat in pats:
                if isinstance(tr_patterns.get(pat), dict):
                    tr_patterns[pat]["accepted"] = max(0, _safe_int(tr_patterns[pat].get("accepted")) - 1)
                    tr_patterns[pat]["sentences"] = max(0, _safe_int(tr_patterns[pat].get("sentences")) - 1)
            continue

        p_rec = para_by_eid.get(eid)
        p1_full = (
            _sp_norm_para(str(p_rec.get("after") or ""))
            if (isinstance(p_rec, dict) and p_rec.get("accepted"))
            else _sp_norm_para(str(pre_by_idx.get(eid) or ""))
        )
        p2_raw = _resolve_post_para(
            eid, str(s_item.get("after") or ""), p1_full or str(s_item.get("before") or "")
        )
        if not p1_full or not p2_raw:
            continue
        p2_full = _sp_norm_para(p2_raw)
        mode = str(s_item.get("mode") or "sentence")
        p1_spans = _sp_sentence_spans(p1_full)
        if mode == "sentence" and isinstance(si, int) and 0 <= si < len(p1_spans):
            s_start, s_end, orig_sent = p1_spans[si]
            # Locate corresponding rewritten span inside p2_full using unchanged prefix/suffix.
            prefix_slice = p1_full[:s_start]
            suffix_slice = p1_full[s_end:]
            if (
                p2_full.startswith(prefix_slice)
                and (not suffix_slice or p2_full.endswith(suffix_slice))
                and len(p2_full) >= len(prefix_slice) + len(suffix_slice)
            ):
                new_sent = p2_full[len(prefix_slice) : len(p2_full) - len(suffix_slice) if suffix_slice else len(p2_full)]
            else:
                p2_spans = _sp_sentence_spans(p2_full)
                new_sent = p2_spans[si][2] if 0 <= si < len(p2_spans) else p2_full
            inv_keys = _style_rewrite_inverts_val_negation(orig_sent, new_sent)
            if not inv_keys:
                continue
            repaired_para = (
                p2_full[: len(prefix_slice)]
                + orig_sent
                + (p2_full[len(p2_full) - len(suffix_slice) :] if suffix_slice else "")
                if (
                    p2_full.startswith(prefix_slice)
                    and (not suffix_slice or p2_full.endswith(suffix_slice))
                )
                else p2_full.replace(new_sent, orig_sent, 1)
            )
        else:
            inv_keys = _style_rewrite_inverts_val_negation(p1_full, p2_full)
            if not inv_keys:
                continue
            repaired_para = p1_full

        if p2_raw in working_tex and repaired_para != p2_full:
            working_tex = working_tex.replace(p2_raw, repaired_para, 1)
            s_item["accepted"] = False
            reasons = list(s_item.get("rejection_reasons") or [])
            reasons.append("finalize_negation_guard: dropped local negation on " + ", ".join(inv_keys))
            s_item["rejection_reasons"] = reasons
            tr_block["n_rejected_by_negation"] = _safe_int(tr_block.get("n_rejected_by_negation")) + 1
            for pat in pats:
                if isinstance(tr_patterns.get(pat), dict):
                    tr_patterns[pat]["accepted"] = max(0, _safe_int(tr_patterns[pat].get("accepted")) - 1)
                    tr_patterns[pat]["sentences"] = max(0, _safe_int(tr_patterns[pat].get("sentences")) - 1)
            rollbacks.append(
                {"kind": "targeted_repair", "element_index": eid, "sentence_index": si, "keys": inv_keys}
            )

    if not rollbacks:
        return record

    record["n_rewrites_accepted"] = sum(
        1 for p_item in paragraphs if isinstance(p_item, dict) and p_item.get("accepted")
    )
    if isinstance(tr_block, dict) and "n_sentences_applied" in tr_block:
        tr_block["n_sentences_applied"] = sum(
            1 for s_item in tr_sents if isinstance(s_item, dict) and s_item.get("accepted")
        )
    record["paper_tex_sha256_after"] = hashlib.sha256(working_tex.encode("utf-8")).hexdigest()
    record["finalize_negation_rollbacks"] = rollbacks
    try:
        with open(paper_path, "w", encoding="utf-8") as fh:
            fh.write(working_tex)
    except OSError as exc:  # noqa: BLE001
        log("Finalize (c3): could not write negation-guarded paper.tex: " + str(exc))
    sp_path = os.path.join(output_dir, "style_pass.json")
    if os.path.isfile(sp_path):
        try:
            _write_json(sp_path, record)
        except OSError as exc:  # noqa: BLE001
            log("Finalize (c3): could not update style_pass.json: " + str(exc))
    log("Finalize (c3): rolled back " + str(len(rollbacks)) + " style_pass negation-inverted rewrite(s)")
    return record


def _span_new_lowercase_words(before: str, after: str) -> list[str]:
    """Return lowercase-start words introduced in *after* that were absent in *before*."""
    if not after or after == before:
        return []
    try:
        from src.latex_sentence_checks import lowercase_sentence_starts
    except Exception:  # noqa: BLE001
        return []
    wrap = lambda s: "\\begin{document}\n" + str(s or "") + "\n\\end{document}\n"
    before_keys = {
        (f["word"], f["snippet"][:60])
        for f in lowercase_sentence_starts(wrap(before))
    }
    introduced: list[str] = []
    for f in lowercase_sentence_starts(wrap(after)):
        if (f["word"], f["snippet"][:60]) not in before_keys:
            if f["word"] not in introduced:
                introduced.append(f["word"])
    return introduced


def _revert_lowercase_start_style_rewrites(
    output_dir: str,
    pre_style_tex: str,
    record: dict,
    log: LogFn,
) -> dict:
    """Deterministic post-style_pass guard rolling back rewrites that introduce a lowercase sentence start.

    Preserves frozen src/style_pass.py untouched while preventing a style rewrite
    (such as stripping a pre-colon lead-in clause) from creating a blocking
    citation_subject_missing / MS_SENTENCE_LOWERCASE_START finding.
    """
    paper_path = os.path.join(output_dir, "paper.tex")
    post_tex = _read_text(paper_path) or ""
    if not pre_style_tex or not post_tex or post_tex == pre_style_tex:
        return record
    try:
        import difflib

        from src.latex_sentence_checks import lowercase_sentence_starts
        from src.style_pass import _normalise_paragraph as _sp_norm_para  # type: ignore
        from src.style_pass import sentence_spans as _sp_sentence_spans  # type: ignore
        from src.style_pass import split_tex_document as _sp_split_doc  # type: ignore
    except Exception:  # noqa: BLE001
        return record

    pre_lc = {
        (f["word"], f["snippet"][:60])
        for f in lowercase_sentence_starts(pre_style_tex)
    }
    post_lc_new = [
        f
        for f in lowercase_sentence_starts(post_tex)
        if (f["word"], f["snippet"][:60]) not in pre_lc
    ]
    if not post_lc_new:
        return record

    pre_doc = _sp_split_doc(pre_style_tex)
    pre_by_idx = {el.original_index: el.text for el in pre_doc.elements}
    pre_paras = pre_doc.paragraphs()
    pre_para_ord = {el.original_index: idx_p for idx_p, el in enumerate(pre_paras)}

    paragraphs = record.get("paragraphs") if isinstance(record.get("paragraphs"), list) else []
    para_by_eid: dict[int, dict] = {}
    for p_item in paragraphs:
        if isinstance(p_item, dict) and isinstance(p_item.get("element_index"), int):
            para_by_eid[p_item["element_index"]] = p_item

    tr_block = record.get("targeted_repair") if isinstance(record.get("targeted_repair"), dict) else {}
    tr_sents = tr_block.get("sentences") if isinstance(tr_block.get("sentences"), list) else []
    tr_patterns = tr_block.get("patterns") if isinstance(tr_block.get("patterns"), dict) else {}

    rolled_back_eids: set[int] = set()
    rollbacks: list[dict] = []
    working_tex = post_tex

    def _resolve_post_para(eid: int, hint_after: str, hint_before: str) -> Optional[str]:
        cur_doc = _sp_split_doc(working_tex)
        if (
            len(cur_doc.elements) == len(pre_doc.elements)
            and 0 <= eid < len(cur_doc.elements)
            and cur_doc.elements[eid].kind == "paragraph"
        ):
            return cur_doc.elements[eid].text
        cur_paras = cur_doc.paragraphs()
        if eid in pre_para_ord and len(cur_paras) == len(pre_paras):
            return cur_paras[pre_para_ord[eid]].text
        safe_hint_after = re.sub(r"\\[A-Za-z]+\*?\{[^{}]*$", "", str(hint_after or ""))
        after_norm = _fingerprint_normalise(safe_hint_after)
        if after_norm:
            for el in cur_paras:
                if after_norm in _fingerprint_normalise(el.text):
                    return el.text
        before_norm = _fingerprint_normalise(hint_before)
        best_text: Optional[str] = None
        best_ratio = 0.0
        for el in cur_paras:
            el_norm = _fingerprint_normalise(el.text)
            if not el_norm:
                continue
            for cand_norm in (before_norm, after_norm):
                if not cand_norm:
                    continue
                ratio = difflib.SequenceMatcher(None, cand_norm, el_norm).ratio()
                if ratio > best_ratio:
                    best_ratio, best_text = ratio, el.text
        return best_text if best_ratio >= 0.45 else None

    # 1. Check accepted paragraph-level rewrites (P0 -> P1).
    for eid, p_item in para_by_eid.items():
        if not p_item.get("accepted"):
            continue
        p0_raw = str(pre_by_idx.get(eid) or p_item.get("before") or "")
        p0_norm = _sp_norm_para(str(p_item.get("before") or p0_raw))
        p1_norm = _sp_norm_para(str(p_item.get("after") or ""))
        bad_words = _span_new_lowercase_words(p0_norm, p1_norm)
        if not bad_words:
            continue
        p2 = _resolve_post_para(eid, p1_norm, p0_norm) or p1_norm
        if p2 and p2 in working_tex and p0_raw:
            working_tex = working_tex.replace(p2, p0_raw, 1)
            p_item["accepted"] = False
            p_item["after"] = p0_norm
            reasons = list(p_item.get("rejection_reasons") or [])
            reasons.append(
                "finalize_lowercase_start_guard: introduced lowercase start (" + ", ".join(bad_words) + ")"
            )
            p_item["rejection_reasons"] = reasons
            rolled_back_eids.add(eid)
            rollbacks.append({"kind": "paragraph", "element_index": eid, "words": bad_words})

    # 2. Check accepted targeted_repair sentence/paragraph rewrites (P1 -> P2).
    for s_item in tr_sents:
        if not isinstance(s_item, dict) or not s_item.get("accepted"):
            continue
        eid = s_item.get("element_index")
        si = s_item.get("sentence_index")
        if not isinstance(eid, int):
            continue
        pats = [str(p) for p in (s_item.get("patterns") or [])]
        if eid in rolled_back_eids:
            s_item["accepted"] = False
            reasons = list(s_item.get("rejection_reasons") or [])
            reasons.append("finalize_lowercase_start_guard: parent paragraph rolled back")
            s_item["rejection_reasons"] = reasons
            for pat in pats:
                if isinstance(tr_patterns.get(pat), dict):
                    tr_patterns[pat]["accepted"] = max(0, _safe_int(tr_patterns[pat].get("accepted")) - 1)
                    tr_patterns[pat]["sentences"] = max(0, _safe_int(tr_patterns[pat].get("sentences")) - 1)
            continue

        p_rec = para_by_eid.get(eid)
        p1_full = (
            _sp_norm_para(str(p_rec.get("after") or ""))
            if (isinstance(p_rec, dict) and p_rec.get("accepted"))
            else _sp_norm_para(str(pre_by_idx.get(eid) or ""))
        )
        p2_raw = _resolve_post_para(
            eid, str(s_item.get("after") or ""), p1_full or str(s_item.get("before") or "")
        )
        if not p1_full or not p2_raw:
            continue
        p2_full = _sp_norm_para(p2_raw)
        mode = str(s_item.get("mode") or "sentence")
        p1_spans = _sp_sentence_spans(p1_full)
        if mode == "sentence" and isinstance(si, int) and 0 <= si < len(p1_spans):
            s_start, s_end, orig_sent = p1_spans[si]
            prefix_slice = p1_full[:s_start]
            suffix_slice = p1_full[s_end:]
            if (
                p2_full.startswith(prefix_slice)
                and (not suffix_slice or p2_full.endswith(suffix_slice))
                and len(p2_full) >= len(prefix_slice) + len(suffix_slice)
            ):
                new_sent = p2_full[
                    len(prefix_slice) : len(p2_full) - len(suffix_slice) if suffix_slice else len(p2_full)
                ]
            else:
                p2_spans = _sp_sentence_spans(p2_full)
                new_sent = p2_spans[si][2] if 0 <= si < len(p2_spans) else p2_full
            bad_words = _span_new_lowercase_words(orig_sent, new_sent)
            if not bad_words:
                continue
            repaired_para = (
                p2_full[: len(prefix_slice)]
                + orig_sent
                + (p2_full[len(p2_full) - len(suffix_slice) :] if suffix_slice else "")
                if (
                    p2_full.startswith(prefix_slice)
                    and (not suffix_slice or p2_full.endswith(suffix_slice))
                )
                else p2_full.replace(new_sent, orig_sent, 1)
            )
        else:
            bad_words = _span_new_lowercase_words(p1_full, p2_full)
            if not bad_words:
                continue
            repaired_para = p1_full

        if p2_raw in working_tex and repaired_para != p2_full:
            working_tex = working_tex.replace(p2_raw, repaired_para, 1)
            s_item["accepted"] = False
            reasons = list(s_item.get("rejection_reasons") or [])
            reasons.append(
                "finalize_lowercase_start_guard: introduced lowercase start (" + ", ".join(bad_words) + ")"
            )
            s_item["rejection_reasons"] = reasons
            for pat in pats:
                if isinstance(tr_patterns.get(pat), dict):
                    tr_patterns[pat]["accepted"] = max(0, _safe_int(tr_patterns[pat].get("accepted")) - 1)
                    tr_patterns[pat]["sentences"] = max(0, _safe_int(tr_patterns[pat].get("sentences")) - 1)
            rollbacks.append(
                {"kind": "targeted_repair", "element_index": eid, "sentence_index": si, "words": bad_words}
            )

    # 3. Fallback paragraph match if any style_pass-introduced lowercase start survived.
    remaining_new = [
        f
        for f in lowercase_sentence_starts(working_tex)
        if (f["word"], f["snippet"][:60]) not in pre_lc
    ]
    if remaining_new:
        cur_doc = _sp_split_doc(working_tex)
        cur_paras = cur_doc.paragraphs()
        for cur_idx, cur_el in enumerate(cur_paras):
            cur_text = cur_el.text
            if not any(f["snippet"][:40] in " ".join(cur_text.split()) for f in remaining_new):
                continue
            cand_pre: Optional[str] = None
            if len(cur_paras) == len(pre_paras):
                cand_pre = pre_paras[cur_idx].text
            else:
                cur_norm = _fingerprint_normalise(cur_text)
                best_ratio = 0.0
                for pre_el in pre_paras:
                    ratio = difflib.SequenceMatcher(
                        None, cur_norm, _fingerprint_normalise(pre_el.text)
                    ).ratio()
                    if ratio > best_ratio:
                        best_ratio, cand_pre = ratio, pre_el.text
                if best_ratio < 0.45:
                    cand_pre = None
            if cand_pre and cand_pre != cur_text and cur_text in working_tex:
                bad_words = _span_new_lowercase_words(cand_pre, cur_text)
                if bad_words:
                    working_tex = working_tex.replace(cur_text, cand_pre, 1)
                    rollbacks.append(
                        {"kind": "paragraph_fallback", "paragraph_index": cur_idx, "words": bad_words}
                    )

    if not rollbacks:
        return record

    record["n_rewrites_accepted"] = sum(
        1 for p_item in paragraphs if isinstance(p_item, dict) and p_item.get("accepted")
    )
    if isinstance(tr_block, dict) and "n_sentences_applied" in tr_block:
        tr_block["n_sentences_applied"] = sum(
            1 for s_item in tr_sents if isinstance(s_item, dict) and s_item.get("accepted")
        )
    record["paper_tex_sha256_after"] = hashlib.sha256(working_tex.encode("utf-8")).hexdigest()
    record["finalize_lowercase_start_rollbacks"] = rollbacks
    try:
        with open(paper_path, "w", encoding="utf-8") as fh:
            fh.write(working_tex)
    except OSError as exc:  # noqa: BLE001
        log("Finalize (c3): could not write lowercase-start-guarded paper.tex: " + str(exc))
    sp_path = os.path.join(output_dir, "style_pass.json")
    if os.path.isfile(sp_path):
        try:
            _write_json(sp_path, record)
        except OSError as exc:  # noqa: BLE001
            log("Finalize (c3): could not update style_pass.json: " + str(exc))
    log("Finalize (c3): rolled back " + str(len(rollbacks)) + " style_pass lowercase-start rewrite(s)")
    return record


def _is_frontier_prose_writer(config: dict) -> tuple[bool, str]:
    """Return ``(True, model_id)`` when ``writer_prose`` resolves to Sonnet/Opus."""
    try:
        from src.agents.provider_resolver import resolve_provider_for_stage

        resolved = resolve_provider_for_stage("writer_prose", config or {})
        model = str(resolved.model or "")
    except Exception:  # noqa: BLE001
        model = ""
    low = model.lower()
    return (("sonnet" in low) or ("opus" in low)), model


def _run_style_pass(ctx: Any, config: dict, output_dir: str, log: LogFn) -> dict:
    """Phase 1e section 4.3: the humanizer-based style pass, if it has landed."""
    vcfg = (config or {}).get("verification") or {}
    style_cfg = vcfg.get("style_pass") or {}
    if not style_cfg.get("enabled", False):
        return {"ran": False, "why": "verification.style_pass.enabled is false"}
    # V7 M1.2: skip post-hoc style rewrites when writer_prose uses a frontier
    # prose model (Sonnet/Opus), preserving src/style_pass.py's frozen hash.
    if bool(style_cfg.get("skip_for_frontier_prose", False)):
        is_frontier, prose_model = _is_frontier_prose_writer(config)
        if is_frontier:
            why = (
                "skipped by verification.style_pass.skip_for_frontier_prose "
                f"(writer_prose={prose_model})"
            )
            record: dict[str, Any] = {
                "ran": False,
                "why": why,
                "model": prose_model,
                "calls": {"n_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_prompt_tokens": 0},
            }
            if output_dir and os.path.isdir(output_dir):
                try:
                    with open(
                        os.path.join(output_dir, "style_pass.json"),
                        "w",
                        encoding="utf-8",
                    ) as fh:
                        json.dump(record, fh, indent=2)
                except OSError:
                    pass
            log("Style pass: skipped (" + why + ")")
            return record
    try:
        from src.style_pass import run_style_pass  # type: ignore
    except Exception as exc:  # noqa: BLE001 - not landed: no-op, recorded
        return {
            "ran": False,
            "why": "src.style_pass.run_style_pass unavailable",
            "error": type(exc).__name__ + ": " + str(exc),
        }
    pre_style_tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
    try:
        record = run_style_pass(ctx, config, log)
    except Exception as exc:  # noqa: BLE001 - a style pass must never lose a paper
        return {"ran": False, "error": type(exc).__name__ + ": " + str(exc)}
    if isinstance(record, dict) and record.get("ran"):
        record = _revert_negation_inverted_style_rewrites(output_dir, pre_style_tex, record, log)
        record = _revert_lowercase_start_style_rewrites(output_dir, pre_style_tex, record, log)
    return record if isinstance(record, dict) else {"ran": True, "record": record}


def _merge_final_check_flags(fail_closed: dict, flags: dict) -> dict:
    """The LAST check battery replaces earlier-battery flags, not ORs them.

    Phase 1f smoke found the failure this prevents: the pre-repair battery (run
    before the (c4) label/token repairs) set
    fail_closed["code_identifier_in_prose"]=True for the Writer's run id; the
    final battery on the repaired text reported the fact clean, but the OR merge
    kept the stale True and the cell blocked on an identifier the released PDF
    no longer contained. The final battery reads every artifact, so its value is
    the state of the run.
    """
    for key, value in flags.items():
        fail_closed[key] = bool(value)
    return fail_closed


def _recount_checks(checks: dict) -> None:
    """Rebuild a checks summary's counts from its findings list."""
    findings = checks.get("findings") or []
    checks["findings"] = findings
    checks["n_findings"] = len(findings)
    by_code: dict[str, int] = {}
    for item in findings:
        code = str(item.get("code") or "unspecified")
        by_code[code] = by_code.get(code, 0) + 1
    checks["by_code"] = by_code


def _merge_checks_findings(checks: dict, findings: list[dict], source: str) -> None:
    """Append one producer's findings to the single release battery summary."""
    if not findings:
        return
    checks.setdefault("findings", []).extend(findings)
    _recount_checks(checks)
    by_source = checks.get("by_source")
    if not isinstance(by_source, dict):
        by_source = {}
        checks["by_source"] = by_source
    by_source[source] = by_source.get(source, 0) + len(findings)


#: The page-check producers: config name -> (module, function).
_PAGE_CHECK_PRODUCERS = {
    "table_checks": ("src.table_checks", "collect_table_findings"),
    "figure_checks": ("src.figure_checks", "collect_release_figure_findings"),
    "prose_checks": ("src.prose_checks", "collect_release_text_findings"),
    # Phase 1h section 4.2 / H32: the figure-side observed facts.
    "figures": ("src.figures.release_facts", "collect_findings"),
    # Phase 1i section 1: the five observed facts (K4/K5/K2) come from one
    # producer with the page-producer signature.
    "observed_facts": ("src.released_facts", "collect_observed_fact_findings"),
    # Phase 1j WP3: the fact-sheet role check.
    "fact_roles": ("src.fact_sheet", "collect_fact_role_findings"),
}


def _collect_page_checks(
    output_dir: str,
    config: dict,
    tex: str,
    results: dict,
    write_records: bool = True,
) -> tuple[list[dict], list[str], list[str]]:
    """Phase 1g page checks from the producer modules the config names.

    verification.finalize.page_checks is the list of producers this run
    requires (e.g. ["table_checks", "figure_checks", "prose_checks"]).  An
    absent config block means the run has no page checks (a pre-1g config keeps
    its old behaviour); a named producer that is missing or raises is an
    unknown and is reported, never skipped as clean.
    """
    names = _finalize_config(config).get("page_checks")
    if not names:
        return [], [], []
    if isinstance(names, str):
        names = [names]
    findings: list[dict] = []
    unavailable: list[str] = []
    errors: list[str] = []
    spec = _spec_for_checks(output_dir, None)
    for name in names:
        module_name, function_name = _PAGE_CHECK_PRODUCERS.get(
            str(name), (f"src.{name}", "collect_findings")
        )
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            unavailable.append(module_name)
            continue
        producer = getattr(module, function_name, None)
        if producer is None:
            unavailable.append(module_name + "." + function_name)
            continue
        # Phase 1j batch 41 (its review): the fact-role producer rewrites
        # fact_sheet.json unless told not to; a recompute of a released run
        # (write_records=False) must not. Only that producer takes the
        # argument; the others refuse extra keywords.
        extra = {"write_sheet": False} if (not write_records and str(name) == "fact_roles") else {}
        try:
            produced = producer(
                output_dir=output_dir,
                config=config,
                tex=tex,
                results=results,
                spec=spec,
                **extra,
            )
        except Exception as exc:  # noqa: BLE001 - an unknown is reported, not clean
            errors.append(
                module_name + ": " + type(exc).__name__ + ": " + str(exc)
            )
            continue
        for item in produced or []:
            findings.append(_as_finding(item, str(name)))
    return findings, unavailable, errors


def _run_checks(
    output_dir: str,
    config: dict,
    tex: str,
    results: dict,
    data_report: dict,
    log: LogFn,
    write_records: bool = True,
) -> tuple[dict, dict, list[str], list[str]]:
    """Run every deterministic check finalize owns.

    Returns (summary, fail_closed_flags, unavailable_modules, check_errors).
    An unavailable module or a raising check is recorded, not swallowed: the
    caller turns it into the finalize_error signal, because an unknown check
    result is not a clean one. ``write_records=False`` (Phase 1j batch 41):
    a recompute of a released run reads its folder and writes nothing into
    it.
    """
    findings: list[dict] = []
    fail_closed: dict[str, bool] = {
        "placeholder_text": False,
        "figure_caption_mismatch": False,
        # Phase 1e section 1 owner-approved facts (each has one producer).
        "assistant_text": False,
        "abstract_missing_primary_result": False,
        "count_as_decimal": False,
        "code_identifier_in_prose": False,
        "citation_outside_bibliography": False,
        "figure_metadata_missing": False,
        "figure_not_rendered": False,
        "required_display_missing": False,
        # G7 is recorded but advisory (Lead ruling 2026-11-02).
        "running_head_invalid": False,
        "primary_analysis_failed": False,
        # Phase 1g observed facts (recorded; blocking per the section-1 rule).
        "table_overflow": False,
        "table_text_mismatch": False,
        "impossible_value": False,
        "identifier_in_display": False,
        "display_claim_false": False,
        "figure_audit_incomplete": False,
        "threshold_mismatch": False,
        "number_spacing": False,
        "software_version_mismatch": False,
        "pipeline_vocabulary": False,
        "citation_subject_missing": False,
        "figure_font_too_small": False,
        "figure_raw_code": False,
        "figure_numbering": False,
        "figure_uncited": False,
        "figure_degenerate": False,
        "figure_duplicate": False,
    }
    unavailable: list[str] = []
    errors: list[str] = []
    summaries: dict[str, Any] = {}

    manuscript, ms_findings, ms_flags, ms_missing, ms_error = (
        _collect_manuscript_checks(output_dir, config, tex)
    )
    if ms_missing:
        unavailable.append(ms_missing)
    if ms_error:
        errors.append("manuscript_checks: " + ms_error)
    findings.extend(ms_findings)
    for key, value in ms_flags.items():
        fail_closed[key] = bool(fail_closed.get(key) or value)
    if manuscript is not None:
        summaries["manuscript_checks"] = {
            "ok": manuscript.get("ok"),
            "counts": manuscript.get("counts") or {},
            "n_findings": len(ms_findings),
        }

    numbers, num_findings, num_missing, num_error = _collect_number_audit(
        output_dir, config, tex, results, data_report
    )
    if num_missing:
        unavailable.append(num_missing)
    if num_error:
        errors.append("number_audit: " + num_error)
    findings.extend(num_findings)
    if numbers is not None:
        counts = numbers.get("counts") or {}
        if not isinstance(counts, dict):
            counts = {}
        summaries["number_audit"] = {
            "ok": numbers.get("ok"),
            "counts": counts,
            "codes": numbers.get("codes") or sorted(counts),
            "n_findings": len(num_findings),
        }

    contract_findings, contract_flags = _collect_writer_contract(output_dir)
    findings.extend(contract_findings)
    for key, value in contract_flags.items():
        fail_closed[key] = bool(fail_closed.get(key) or value)

    figures, fig_findings, fig_flags, fig_missing, fig_error = _collect_figure_contract(
        output_dir, config, results
    )
    if fig_missing:
        unavailable.append(fig_missing)
    if fig_error:
        errors.append("figure_contract: " + fig_error)
    findings.extend(fig_findings)
    for key, value in fig_flags.items():
        fail_closed[key] = bool(fail_closed.get(key) or value)
    if figures is not None:
        summaries["figure_contract"] = {
            "ok": figures.get("ok"),
            "checked": figures.get("checked"),
            "counts": figures.get("counts") or {},
            "n_findings": len(fig_findings),
        }

    advisory_errors: list[str] = []
    table_findings, table_error = _collect_table_audit(output_dir)
    if table_error:
        # An advisory check that raised is recorded, not promoted: it is not
        # one of the owner-approved fail-closed facts.
        advisory_errors.append("table_audit: " + table_error)
    findings.extend(table_findings)
    if table_findings:
        summaries["table_audit"] = {"n_findings": len(table_findings)}

    method_findings, method_summary, method_error = _collect_methods_checks(
        output_dir, config, results, tex, write=write_records
    )
    if method_error:
        advisory_errors.append("methods_checks: " + method_error)
    findings.extend(method_findings)
    if method_summary:
        summaries["methods_checks"] = {
            "ok": method_summary.get("ok"),
            "counts": method_summary.get("counts") or {},
            "n_findings": len(method_findings),
        }

    literature_findings, literature_summary, literature_error = (
        _collect_literature_audit(output_dir)
    )
    if literature_error:
        advisory_errors.append("literature_quality: " + literature_error)
    findings.extend(literature_findings)
    if literature_summary:
        summaries["literature_quality"] = {
            "n_findings": len(literature_findings),
        }

    # Phase 1e section 2.2: the locked spec's primary analysis.  A required
    # result that is missing or carries an error is the fact; the release
    # mapping lives in release.py.
    spec = _read_json(os.path.join(output_dir, "research_spec.json"))
    primary = _collect_primary_analysis(output_dir, results)
    summaries["primary_analysis"] = primary
    if primary.get("failed"):
        fail_closed["primary_analysis_failed"] = True

    # Phase 1e section 1: every approved fact observed by any producer sets
    # its fail_closed flag (the count is read from by_code by release.py).
    _flag_findings(findings, fail_closed)
    # G7 stays advisory: the check exists and is measured, but a new blocking
    # fact needs owner approval (Lead ruling 2026-11-02).
    fail_closed["running_head_invalid"] = any(
        str(finding.get("code")) == "MS_RUNNING_HEAD"
        for finding in findings
    )

    by_code: dict[str, int] = {}
    for finding in findings:
        code = str(finding.get("code") or "unspecified")
        by_code[code] = by_code.get(code, 0) + 1
    summary = {
        "findings": findings,
        "n_findings": len(findings),
        "by_code": by_code,
        "by_source": {
            source: sum(1 for f in findings if f.get("source") == source)
            for source in (
                "manuscript_checks",
                "number_audit",
                "figure_contract",
                "writer_contract",
                "table_audit",
                "methods_checks",
                "literature_quality",
                "figure_checks",
            )
        },
        "primary_analysis": primary,
        "fail_closed": fail_closed,
        "unavailable": unavailable,
        "errors": errors,
        "advisory_errors": advisory_errors,
        "modules": summaries,
    }
    # Phase 1d section 2.1: a check that has not been calibrated on the
    # labeled fixture is not a passing check. Annotate every observed code
    # with its measured recall, and name the unvalidated ones.
    summary["calibration"] = _calibration_annotation(findings, config)
    by_code_calibration = summary["calibration"].get("by_code") or {}
    for source, entry in summaries.items():
        if not isinstance(entry, dict):
            continue
        codes = sorted(
            {
                str(finding.get("code") or "unspecified")
                for finding in findings
                if finding.get("source") == source
            }
        )
        entry["codes"] = codes
        entry["n_findings"] = len(
            [f for f in findings if f.get("source") == source]
        )
        if codes:
            entry["calibrated"] = all(
                (by_code_calibration.get(code) or {}).get("calibrated") is True
                for code in codes
            )
        else:
            entry["calibrated"] = True
            entry["calibration_note"] = "no finding observed from this module"
    if summary["calibration"]["unvalidated_codes"]:
        log(
            "Finalize (c): UNVALIDATED check(s) observed with no measured "
            "fixture recall: "
            + ", ".join(summary["calibration"]["unvalidated_codes"])
        )
    log(
        "Finalize (c): deterministic checks: "
        + str(len(findings))
        + " finding(s)"
        + (
            " (fail-closed: "
            + ", ".join(sorted(code for code, hit in fail_closed.items() if hit))
            + ")"
            if any(fail_closed.values())
            else ""
        )
    )
    return summary, fail_closed, unavailable, errors


# ---------------------------------------------------------------------------
# (c2) The runtime post-write consistency review (Phase 1d section 2.6)
# ---------------------------------------------------------------------------
#
# The deterministic checks catch what arithmetic catches. The reader-visible
# contradictions in the p1j paper (F10-F17) are conflicts BETWEEN spans: two
# values for one quantity, a caption naming a different model than the sidecar,
# a sentence describing a table column that does not exist. Section 2.6 gives
# the Critic a checklist for exactly these; this is that checklist with runtime
# teeth: it runs once over the FINISHED paper inside VERIFYING, and every
# major/critical finding is routed to a targeted rewrite. What cannot be fixed
# in two rounds is recorded, not hidden.
#
# The review is advisory to the release decision with one exception the owner
# named: a review finding whose code is figure_caption_mismatch is an observed
# figure/caption disagreement and joins the same fail-closed fact. A truncated
# or failed review is recorded as such and does not block.

DEFAULT_CONSISTENCY_MAX_TOKENS = 32768
DEFAULT_CONSISTENCY_MAX_REWRITES = 2
#: Round nine (2026-11-09, N10 Part 5): the finalize content-repair step's two
#: limits (owner-approved with the prompt, after the round-1 count showed no
#: completed run needed more than 60 calls: the nine used 1, 15, 18, 35, 35, 1,
#: 15, 13 and 21; the stopped ho_psy_efficacy cell used 286). At most 60 model
#: calls in the step per run (the review call plus every targeted-rewrite and
#: equivalence-judge call), and at most 2 rewrite attempts per sentence. When a
#: limit is reached the sentence is kept as it is, the finding is recorded as
#: left unrepaired with the reason, and the run goes on; the finding keeps its
#: release effect.
CONTENT_REPAIR_MAX_CALLS = 60
CONTENT_REPAIR_MAX_SENTENCE_ATTEMPTS = 2


class _ConsistencyCallBudget:
    """Count the consistency step's model calls against its per-run limit."""

    def __init__(self, limit: int = CONTENT_REPAIR_MAX_CALLS) -> None:
        self.limit = int(limit)
        self.used = 0
        self.reached = False

    def spend(self) -> bool:
        if self.used >= self.limit:
            self.reached = True
            return False
        self.used += 1
        return True

    def to_dict(self) -> dict[str, Any]:
        return {"limit": self.limit, "used": self.used, "reached": self.reached}


class _ConsistencyBudgetReached(RuntimeError):
    """Raised inside the real rewriter when the step's call budget is exhausted."""


def _consistency_call_budget(ctx: Any) -> "_ConsistencyCallBudget | None":
    return getattr(ctx, "_consistency_call_budget", None)
DEFAULT_CONSISTENCY_SEVERITY_FLOOR = "major"
CONSISTENCY_REVIEW_TOKENS_WARNING = (
    "the section 2.6 Critic replay needs at least 32768 output tokens: at 8192 "
    "it truncates before emitting any finding"
)

_CONSISTENCY_SEVERITY_ORDER = {"critical": 0, "major": 1, "minor": 2}

#: The authoritative checklist lives HERE, in the dynamic review prompt, not
#: only in agent_prompts/critic.yaml: the Critic prompt has a length cap and
#: may be trimmed, and the runtime review must keep the full C1-C6 text.
#: The prompt-file section, when present, is appended as the Critic's own
#: graded version so the two cannot silently disagree.
_CONSISTENCY_CHECKLIST = """# Consistency Checklist (Phase 1d section 2.6)

Apply every item below to the FINISHED manuscript. A finding exists only
when TWO spans conflict; quote BOTH verbatim.

| id | item | what a violation looks like |
|---|---|---|
| C1 | same estimand described the same way everywhere | Methods says a test used the continuous achievement score; Discussion says the interaction was with an achievement tertile. |
| C2 | same quantity, same number | one standard bootstrap interval is [.76, .82] in Results and [.76, .83] in Discussion for the same model and interval type. |
| C3 | figure, caption and model agree | the caption says "the best-performing model" while the figure metadata names RandomForest and results.best_model is StackingEnsemble; a caption says "deciles" for equal-width bins; a described bin or trend contradicts the plotted values. |
| C4 | the text describes only columns that exist | the prose says the balanced-accuracy and positive-class columns carry the information, but the table header has only AUC, Accuracy and AUC CI. |
| C5 | every subgroup or comparative claim carries an interval | "discrimination was lower for Black and Hispanic students than for White and Asian students" with no interval for the difference, or a direction called unambiguous with no interval. |
| C6 | no duplicate sections | two Limitations or two Future Directions headings; the same study summarized in three or more sections instead of a later back-reference. |

Rules for findings:
- Quote both sides verbatim in span_a and span_b, each with a page, section
  or artifact path in where_a and where_b. Never paraphrase a quote.
- fix_instruction says exactly which span becomes which; it must not invent
  a number, model, citation or source.
- severity: critical when the reader cannot tell which value or model is
  meant; major when one of the two spans is wrong and must change; minor for
  wording that misleads without changing a number or model.
- If only one span can be found it is NOT a consistency finding; omit it.
"""


def _consistency_config(config: dict) -> dict:
    """verification.consistency_review; OFF unless a config enables it."""
    block = ((config or {}).get("verification") or {}).get("consistency_review")
    if not isinstance(block, dict):
        block = {}
    return {
        "enabled": bool(block.get("enabled", False)),
        "max_tokens": _safe_int(
            block.get("max_tokens"), DEFAULT_CONSISTENCY_MAX_TOKENS
        )
        or DEFAULT_CONSISTENCY_MAX_TOKENS,
        "max_rewrites": _safe_int(
            block.get("max_rewrites"), DEFAULT_CONSISTENCY_MAX_REWRITES
        )
        or DEFAULT_CONSISTENCY_MAX_REWRITES,
        "severity_floor": str(
            block.get("severity_floor") or DEFAULT_CONSISTENCY_SEVERITY_FLOOR
        ).lower(),
    }


def _consistency_prompt_path(config: dict) -> str:
    prompts_dir = ((config or {}).get("paths") or {}).get("agent_prompts")
    if isinstance(prompts_dir, str) and prompts_dir:
        path = prompts_dir
        if not os.path.isabs(path):
            path = os.path.join(_REPO_ROOT, path)
        return os.path.join(path, "critic.yaml")
    return os.path.join(_REPO_ROOT, "agent_prompts", "critic.yaml")


def _load_consistency_checklist(config: dict) -> str:
    """The full C1-C6 checklist, embedded in the dynamic review prompt.

    The built-in text is authoritative (Lead ruling 2026-11-01: critic.yaml is
    capped and may be trimmed, so the runtime review may not depend on it).
    When the Critic's own prompt still carries the section, it is appended as
    the graded version; a missing or trimmed prompt changes nothing.
    """
    extracted = _extract_critic_consistency_checklist(config)
    if not extracted:
        return _CONSISTENCY_CHECKLIST
    return (
        _CONSISTENCY_CHECKLIST
        + "\n\nThe Critic's own graded checklist (agent_prompts/critic.yaml):\n"
        + extracted
    )


def _extract_critic_consistency_checklist(config: dict) -> str:
    """The consistency section of agent_prompts/critic.yaml, if still present."""
    path = _consistency_prompt_path(config)
    try:
        import yaml

        with open(path, encoding="utf-8") as fh:
            payload = yaml.safe_load(fh) or {}
        prompt = str(payload.get("system_prompt") or "")
    except Exception:  # noqa: BLE001 - a missing prompt is not a review failure
        return ""
    match = re.search(
        r"(?ms)^#\s*Consistency Checklist.*?(?=^#\s*Your Role)",
        prompt,
    )
    return match.group(0).strip() if match else ""


def _get_writer_agent(ctx: Any, config: dict, log: LogFn) -> Any:
    """One Writer agent per finalize, built lazily and cached on the context."""
    cached = getattr(ctx, "_finalize_writer_agent", None)
    if cached is not None:
        return cached
    try:
        from src.agents.writer import Writer

        agent = Writer(ctx, "writer", config)
    except Exception as exc:  # noqa: BLE001 - the caller records the review as failed
        log("Finalize (c2): consistency review Writer unavailable: " + str(exc))
        return None
    try:
        setattr(ctx, "_finalize_writer_agent", agent)
    except Exception:  # noqa: BLE001 - caching is optional
        pass
    return agent


def _mark_consistency_truncation_unused(ctx: Any, before: int) -> None:
    """The review discarded a truncated response: its content was not used."""
    records = getattr(ctx, "truncation_records", None)
    if not isinstance(records, list):
        return
    for record in records[before:]:
        if not isinstance(record, dict):
            continue
        record["used"] = False
        record["disposition"] = "truncated_output_unused"
        record["retried"] = False
        record["replaced_by_retry"] = False
        record["note"] = "consistency-review response was discarded, not used"


def _consistency_raw_response(
    ctx: Any, config: dict, prompt: str, log: LogFn
) -> dict:
    """One JSON-first consistency-review call through the Writer agent.

    Returns {text, truncated, error, model, max_tokens}. Split out so tests
    can drive the review without a model: a fake here is a fake LLM.
    """
    cfg = _consistency_config(config)
    writer = _get_writer_agent(ctx, config, log)
    if writer is None:
        return {
            "text": None,
            "truncated": False,
            "error": "Writer agent unavailable",
            "model": None,
            "max_tokens": cfg["max_tokens"],
        }
    max_tokens = cfg["max_tokens"]
    budget = _consistency_call_budget(ctx)
    if budget is not None and not budget.spend():
        return {
            "text": None,
            "truncated": False,
            "error": (
                "the finalize content-repair step's model-call limit ("
                + str(budget.limit) + ") was reached before the review call"
            ),
            "model": getattr(writer, "model", None),
            "max_tokens": max_tokens,
        }
    records = getattr(ctx, "truncation_records", None)
    before = len(records) if isinstance(records, list) else 0
    try:
        from src.agents.base import TruncatedResponseError

        text = writer.call_llm(
            prompt, max_tokens=max_tokens, on_truncation="raise"
        )
    except TruncatedResponseError:
        _mark_consistency_truncation_unused(ctx, before)
        return {
            "text": None,
            "truncated": True,
            "error": None,
            "model": getattr(writer, "model", None),
            "max_tokens": max_tokens,
        }
    except Exception as exc:  # noqa: BLE001 - the caller records it as not-run
        return {
            "text": None,
            "truncated": False,
            "error": type(exc).__name__ + ": " + str(exc),
            "model": getattr(writer, "model", None),
            "max_tokens": max_tokens,
        }
    return {
        "text": text,
        "truncated": False,
        "error": None,
        "model": getattr(writer, "model", None),
        "max_tokens": max_tokens,
    }


def _numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text or ""))


def _make_consistency_rewriter(
    ctx: Any, config: dict, log: LogFn
) -> Callable[..., str]:
    """A targeted-rewrite callable backed by the same Writer agent.

    The instruction names which span becomes which. The rewriter may not
    introduce a number that the sentence did not already state; the caller
    enforces that, so a model cannot "fix" a conflict by inventing a value.
    """

    def rewrite(instruction: str, sentence: str, finding: Any = None) -> str:
        writer = _get_writer_agent(ctx, config, log)
        if writer is None:
            return ""
        conflict = ""
        if isinstance(finding, dict):
            conflict = (
                "\nSPAN A (" + _text_short(finding.get("where_a"), 120) + "): "
                + _text_short(finding.get("span_a"), 400)
                + "\nSPAN B (" + _text_short(finding.get("where_b"), 120) + "): "
                + _text_short(finding.get("span_b"), 400)
            )
        prompt = (
            "Rewrite ONE sentence of a finished LaTeX manuscript so it no "
            "longer contradicts the other span below. Your task: "
            + (instruction or "make the sentence consistent with the other span")
            + conflict
            + "\n\nRules: keep the LaTeX commands already in the sentence; do "
            "NOT introduce a number that the sentence does not already "
            "contain (if the correct value is not in the sentence, return "
            "DELETE and the sentence will be handled by the caller); do not "
            "invent a citation; return ONLY the rewritten sentence on one "
            "line.\n\nSENTENCE:\n"
            + (sentence or "")
        )
        from src.rewrite_contract import (  # noqa: PLC0415 - optional module
            JUDGE_PROMPT,
            rewrite_with_contract,
            unmask,
        )

        def masked_call(masked: str) -> str:
            budget = _consistency_call_budget(ctx)
            if budget is not None and not budget.spend():
                raise _ConsistencyBudgetReached()
            masked_prompt = (
                "Rewrite ONE sentence of a finished LaTeX manuscript so it no "
                "longer contradicts the other span below. Your task: "
                + (instruction or "make the sentence consistent with the other span")
                + conflict
                + "\n\nRules: keep every placeholder of the form U+27E6nU+27E7 "
                "EXACTLY as written -- those are locked numbers, citations and "
                "LaTeX tokens and may not be changed, added or removed; do not "
                "invent a citation; return ONLY the rewritten sentence on one "
                "line. If the correct value is not in the sentence, return "
                "DELETE.\n\nSENTENCE:\n"
                + masked
            )
            return _clean_llm_rewrite(writer.call_llm(masked_prompt, max_tokens=1200))

        def equivalence_judge(original: str, rewritten: str) -> str:
            budget = _consistency_call_budget(ctx)
            if budget is not None and not budget.spend():
                raise _ConsistencyBudgetReached()
            judge_prompt = JUDGE_PROMPT.replace(
                "<<<ORIGINAL>>>", original
            ).replace("<<<REWRITTEN>>>", rewritten)
            return writer.call_llm(
                judge_prompt, max_tokens=800, temperature_override=0
            )

        try:
            contract = rewrite_with_contract(
                sentence or "",
                llm_call=masked_call,
                judge_call=equivalence_judge,
                max_attempts=2,
                mode="sentence",
                kind="consistency",
                where=str(finding.get("code") if isinstance(finding, dict) else ""),
                log_path=os.path.join(str(getattr(ctx, "output_dir", "") or ""), "rewrites.json"),
            )
        except _ConsistencyBudgetReached:
            rewrite.budget_reached = True  # type: ignore[attr-defined]
            return ""
        if not contract.get("accepted"):
            log(
                "Finalize (c2): targeted rewrite rejected by the rewrite "
                "contract: " + "; ".join(contract.get("rejection_reasons") or [])
            )
            # Section 2.4: keep the ORIGINAL text; never splice partial output.
            return sentence or ""
        cleaned = unmask(contract.get("text") or "", contract.get("mapping") or {}).strip()
        if not cleaned or cleaned.upper().startswith("DELETE"):
            return sentence or ""
        return cleaned

    def unavailable() -> bool:
        return _get_writer_agent(ctx, config, log) is None

    rewrite.unavailable = unavailable  # type: ignore[attr-defined]
    return rewrite


def _text_short(value: Any, limit: int) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "..."


def _summarise_nested(node: Any, *, depth: int = 0, limit: int = 12) -> Any:
    """A compact, JSON-safe view of one nested results block."""
    if depth > 2:
        return None
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for index, key in enumerate(sorted(node)):
            if index >= limit:
                out["..."] = "truncated"
                break
            value = node[key]
            if isinstance(value, (str, int, float, bool)) or value is None:
                if isinstance(value, str) and len(value) > 300:
                    value = value[:300] + "..."
                out[str(key)] = value
            else:
                out[str(key)] = _summarise_nested(value, depth=depth + 1, limit=6)
        return out
    if isinstance(node, list):
        if node and all(isinstance(item, (str, int, float)) for item in node):
            return node[:limit]
        return [
            _summarise_nested(item, depth=depth + 1, limit=6)
            for item in node[:limit]
            if isinstance(item, (dict, list))
        ]
    return node


def _build_consistency_evidence(
    ctx: Any,
    config: dict,
    output_dir: str,
    results: dict,
    data_report: dict,
    tables_result: dict,
) -> dict:
    """The artifact facts the review compares the prose against."""
    evidence: dict[str, Any] = {}
    if isinstance(results, dict):
        evidence["best_model"] = results.get("best_model")
        evidence["best_single_model"] = results.get("best_single_model")
    try:
        from src import registry_resolver, results_view
        from src.numbers import inventory

        entries = inventory(results, data_report)
        if registry_resolver.active() is not None:
            entries = results_view.agent_key_entries(entries, results)
        priority = sorted(
            entries,
            key=lambda entry: (
                0
                if any(
                    marker in entry.key.lower()
                    for marker in (
                        "best_model",
                        "auc",
                        "icc",
                        "ci",
                        "interval",
                        "sample",
                        "n_",
                    )
                )
                else 1,
                entry.key,
            ),
        )
        evidence["canonical_numbers"] = [
            {"key": entry.key, "rendered": entry.rendered, "type": entry.kind}
            for entry in priority[:150]
        ]
    except Exception:  # noqa: BLE001 - evidence degrades, the review still runs
        evidence["canonical_numbers"] = []
    contract = (tables_result or {}).get("contract") or {}
    if not contract:
        try:
            from src.tables import table_contract, write_tables

            contract = table_contract(write_tables(results, output_dir))
        except Exception:  # noqa: BLE001
            contract = {}
    evidence["table_contract"] = contract
    try:
        from src.figure_contract import build_sidecars

        sidecars = build_sidecars(output_dir, results=results, data_report=data_report)
        evidence["figures"] = [
            {
                key: sidecar.get(key)
                for key in (
                    "file",
                    "model",
                    "estimand",
                    "binning",
                    "caption",
                    "n",
                    "threshold",
                )
                if sidecar.get(key) is not None
            }
            for sidecar in sidecars[:20]
            if isinstance(sidecar, dict)
        ]
    except Exception:  # noqa: BLE001
        evidence["figures"] = []
    if isinstance(results, dict):
        subgroups = results.get("subgroup_performance")
        if isinstance(subgroups, (dict, list)):
            evidence["subgroup_cells"] = _summarise_nested(subgroups, limit=12)
    accounting: dict[str, Any] = {}
    if isinstance(data_report, dict):
        for key in (
            "original_n",
            "analytic_n",
            "n_train",
            "n_test",
            "outcome_variable",
            "n_predictors_raw",
            "n_predictors_encoded",
        ):
            if data_report.get(key) is not None:
                accounting["data_report." + key] = data_report[key]
    if isinstance(results, dict):
        for key in sorted(results):
            lowered = key.lower()
            if any(
                marker in lowered
                for marker in ("cluster", "sample", "split", "n_test", "n_train")
            ) and isinstance(results[key], (int, float, str)):
                accounting["results." + key] = results[key]
    evidence["sample_accounting"] = accounting
    return evidence


def _build_consistency_prompt(
    paper_tex: str, evidence: dict, checklist: str
) -> str:
    evidence_text = json.dumps(evidence, indent=1, default=str)
    if len(evidence_text) > 30000:
        evidence_text = evidence_text[:30000] + "\n... (evidence truncated)"
    paper = paper_tex or ""
    if len(paper) > 140000:
        paper = paper[:140000] + "\n... (manuscript truncated for the review)"
    return (
        "You are the post-write consistency reviewer for one finished academic "
        "manuscript. Compare spans in the manuscript against each other and "
        "against the artifact evidence. Apply this checklist:\n\n"
        + checklist
        + "\n\nEVIDENCE FROM THE RUN'S OWN ARTIFACTS (JSON):\n"
        + evidence_text
        + "\n\nMANUSCRIPT (LaTeX source):\n"
        + paper
        + "\n\nReturn ONLY one JSON object, with no prose before or after it, "
        "in exactly this shape:\n"
        '{"consistency_findings": [{"code": "one of '
        "figure_caption_mismatch|duplicate_quantity_value|"
        "moderation_description_mismatch|table_column_absent|"
        "subgroup_claim_no_interval|duplicate_section|"
        "estimand_description_conflict|internal_inconsistency\", "
        '"severity": "critical"|"major"|"minor", '
        '"where_a": "section/page artifact path", "span_a": "verbatim quote 1", '
        '"where_b": "section/page artifact path", "span_b": "verbatim quote 2", '
        '"fix_instruction": "exactly which span becomes which"}]}\n'
        "A finding must quote BOTH conflicting spans verbatim; omit any item "
        "where you cannot. Do not invent numbers, models or spans. Return "
        "{\"consistency_findings\": []} when the manuscript is consistent."
    )


def _normalise_consistency_finding(item: Any) -> Optional[dict]:
    if not isinstance(item, dict):
        return None
    span_a_raw = item.get("span_a")
    span_b_raw = item.get("span_b")
    if isinstance(span_a_raw, dict):
        span_a = str(span_a_raw.get("quote") or span_a_raw.get("text") or "")
        where_a = str(span_a_raw.get("where") or "")
    else:
        span_a = str(span_a_raw or item.get("quote_a") or "")
        where_a = str(item.get("where_a") or "")
    if isinstance(span_b_raw, dict):
        span_b = str(span_b_raw.get("quote") or span_b_raw.get("text") or "")
        where_b = str(span_b_raw.get("where") or "")
    else:
        span_b = str(span_b_raw or item.get("quote_b") or "")
        where_b = str(item.get("where_b") or "")
    if not span_a.strip() or not span_b.strip():
        return None
    target = item.get("target_rewrite")
    if isinstance(target, dict):
        fix_instruction = str(target.get("instruction") or "")
        target_agent = target.get("agent")
    else:
        fix_instruction = str(target or "")
        target_agent = None
    fix_instruction = fix_instruction or str(item.get("fix_instruction") or "")
    severity = str(item.get("severity") or "major").lower()
    if severity not in _CONSISTENCY_SEVERITY_ORDER:
        severity = "major"
    code = str(
        item.get("code")
        or item.get("checklist_id")
        or item.get("id")
        or "consistency_conflict"
    )
    return {
        "code": code,
        "checklist_id": str(item.get("checklist_id") or item.get("id") or ""),
        "severity": severity,
        "where_a": where_a,
        "span_a": span_a,
        "where_b": where_b,
        "span_b": span_b,
        "fix_instruction": fix_instruction,
        "target_agent": target_agent,
    }


def _parse_consistency_findings(text: Optional[str]) -> tuple[list[dict], Optional[str]]:
    """Parse the JSON-first review response; return (findings, error)."""
    if not text:
        return [], "the consistency review returned no text"
    payload: Any = None
    try:
        payload = json.loads(text)
    except ValueError:
        try:
            from src.agents.base import parse_llm_json

            payload = parse_llm_json(text)
        except Exception:  # noqa: BLE001 - fall back to the braces in the text
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                try:
                    payload = json.loads(text[start : end + 1])
                except ValueError:
                    payload = None
    if not isinstance(payload, dict):
        return [], "the consistency review response was not a JSON object"
    raw = payload.get("consistency_findings")
    if raw is None:
        raw = payload.get("findings")
    if not isinstance(raw, list):
        return [], "the consistency review response carried no findings list"
    findings = [
        normalised
        for normalised in (_normalise_consistency_finding(item) for item in raw)
        if normalised is not None
    ]
    dropped = len(raw) - len(findings)
    if dropped:
        return findings, (
            str(dropped)
            + " consistency finding(s) dropped because they did not quote two spans"
        )
    return findings, None


def _find_span_bounds(tex: str, quote: str) -> Optional[tuple[int, int]]:
    """Locate a quoted span in the LaTeX source, tolerating whitespace."""
    needle = str(quote or "").strip()
    if len(needle) < 8:
        return None
    index = tex.find(needle)
    if index >= 0:
        return index, index + len(needle)
    compact = " ".join(needle.split())
    index = tex.find(compact)
    if index >= 0:
        return index, index + len(compact)
    pattern = re.escape(needle)
    pattern = re.sub(r"(?:\\\s|\\s)+", r"\\s+", pattern)
    try:
        match = re.search(pattern, tex)
    except re.error:  # noqa: BLE001 - a bad regex is a missing span, not a crash
        return None
    return (match.start(), match.end()) if match else None


def _latex_safe_sentence(text: str) -> bool:
    """True when a rewritten sentence is safe to splice into paper.tex.

    A consistency rewrite once turned a caption into a LaTeX fatal error: the
    replacement text carried an unescaped % (a comment that swallowed the
    caption's closing brace) or unbalanced braces, and the whole released PDF
    failed to compile (Phase 1d smoke gate). A rewrite that cannot be proved
    syntactically neutral is rejected and logged; it is never applied.
    """
    i = 0
    depth = 0
    n = len(text or "")
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        elif ch == "%":
            return False
        i += 1
    return depth == 0


def _apply_consistency_rewrites(
    tex: str,
    findings: list[dict],
    rewriter: Callable[..., str],
    config: dict,
    log: LogFn,
    limits: "dict[str, Any] | None" = None,
    budget: "_ConsistencyCallBudget | None" = None,
) -> tuple[str, list[dict]]:
    """Route every finding at/above the severity floor to a targeted rewrite.

    Two rewrite rounds at most per paper; each finding is attempted at most
    max_rewrites times. A rewrite that introduces a number the sentence did
    not already state is rejected (never invent a value to settle a conflict).
    """
    cfg = _consistency_config(config)
    floor = _CONSISTENCY_SEVERITY_ORDER.get(
        str(cfg.get("severity_floor")), _CONSISTENCY_SEVERITY_ORDER["major"]
    )
    max_rewrites = int(cfg.get("max_rewrites") or DEFAULT_CONSISTENCY_MAX_REWRITES)
    limits_payload: dict[str, Any] = limits if isinstance(limits, dict) else {}
    limits_payload.setdefault(
        "model_calls",
        budget.to_dict() if budget is not None else {
            "limit": CONTENT_REPAIR_MAX_CALLS, "used": 0, "reached": False,
        },
    )
    limits_payload.setdefault(
        "sentence_attempts",
        {"limit": CONTENT_REPAIR_MAX_SENTENCE_ATTEMPTS, "used": 0, "reached": False},
    )
    attempts_by_sentence: dict[str, int] = {}
    records: list[dict] = []
    for finding in findings:
        record = dict(finding)
        record.update(
            {"status": "logged", "rewrite_rounds": 0, "reason": ""}
        )
        records.append(record)
    for _round in range(1, max_rewrites + 1):
        changed_any = False
        for record in records:
            if record["status"] == "fixed":
                continue
            if (
                _CONSISTENCY_SEVERITY_ORDER.get(record["severity"], 9)
                > floor
            ):
                record["reason"] = (
                    "below the configured severity floor; recorded, not rewritten"
                )
                continue
            if record["rewrite_rounds"] >= max_rewrites:
                continue
            span = _find_span_bounds(tex, record["span_b"]) or _find_span_bounds(
                tex, record["span_a"]
            )
            if span is None:
                record["reason"] = "neither quoted span was found in paper.tex"
                continue
            bounds = _sentence_bounds(tex, span[0], span[1])
            if bounds is None:
                record["reason"] = "the quoted span sits in an unsafe sentence"
                continue
            sentence, start, end = bounds
            sentence_key = _fingerprint_normalise(sentence)
            attempts = attempts_by_sentence.get(sentence_key, 0)
            if attempts >= CONTENT_REPAIR_MAX_SENTENCE_ATTEMPTS:
                record["reason"] = (
                    "left unrepaired: the "
                    + str(CONTENT_REPAIR_MAX_SENTENCE_ATTEMPTS)
                    + "-rewrite-attempt limit for this sentence was reached"
                )
                limits_payload["sentence_attempts"]["reached"] = True
                continue
            record["original_sentence"] = sentence
            replacement = rewriter(
                record.get("fix_instruction") or "", sentence, record
            )
            attempts_by_sentence[sentence_key] = attempts + 1
            record["sentence_attempt"] = attempts + 1
            limits_payload["sentence_attempts"]["used"] = max(
                int(limits_payload["sentence_attempts"].get("used") or 0),
                attempts + 1,
            )
            budget_reached = bool(getattr(rewriter, "budget_reached", False)) or (
                budget is not None and budget.reached
            )
            record["rewrite_rounds"] += 1
            if budget_reached:
                record["reason"] = (
                    "left unrepaired: the "
                    + str(CONTENT_REPAIR_MAX_CALLS)
                    + "-model-call limit for the content-repair step was reached"
                )
                limits_payload["model_calls"]["reached"] = True
                if budget is not None:
                    limits_payload["model_calls"]["used"] = budget.used
                break
            if not replacement:
                record["reason"] = "the rewriter returned no replacement"
                continue
            # Phase 1h section 3 (J3): a consistency finding is "fixed" only
            # when the bytes changed. The 1f code spliced a rejected rewrite's
            # original sentence back and marked it fixed (41/42 no-ops in the
            # five I11 cells), which also fingerprint-ed unchanged text.
            if _fingerprint_normalise(replacement) == _fingerprint_normalise(sentence):
                record["status"] = "rejected"
                record["reason"] = (
                    "the rewrite returned the original sentence (no bytes "
                    "changed); rejected as a rewrite, recorded as such"
                )
                continue
            # The correct value for a consistency fix comes from the OTHER
            # span, so that span's numbers are allowed; a number found in
            # neither span is invented and the rewrite is rejected.
            allowed_numbers = (
                _numbers_in(sentence)
                | _numbers_in(record.get("span_a"))
                | _numbers_in(record.get("span_b"))
            )
            introduced = _numbers_in(replacement) - allowed_numbers
            if introduced:
                record["reason"] = (
                    "rewrite rejected: it introduced number(s) neither span "
                    "states: " + ", ".join(sorted(introduced)[:5])
                )
                continue
            if not _latex_safe_sentence(replacement):
                record["reason"] = (
                    "rewrite rejected: unsafe LaTeX (unbalanced braces or an "
                    "unescaped special that would swallow the closing brace)"
                )
                continue
            # PHASE1I section 1 (K9): an LLM rewrite that changes a math span,
            # or leaves a delimiter unbalanced, is rejected and the previous
            # text stays. This is the ho_psy_interest step-11 shape: the
            # rewrite unit began with a stray closing display bracket and the
            # model returned prose without it.
            from src.rewrite_contract import (
                math_delimiter_imbalance,
                validate_math_preserved,
            )

            math_ok, math_reasons = validate_math_preserved(sentence, replacement)
            if not math_ok:
                record["reason"] = (
                    "rewrite rejected: math did not survive the rewrite ("
                    + "; ".join(math_reasons)
                    + ")"
                )
                continue
            candidate_tex = tex[:start] + replacement + tex[end:]
            if math_delimiter_imbalance(candidate_tex) != math_delimiter_imbalance(tex):
                record["reason"] = (
                    "rewrite rejected: it would leave a math delimiter "
                    "unbalanced in paper.tex"
                )
                continue
            tex = candidate_tex
            record["status"] = "fixed"
            record["rewritten_sentence"] = replacement
            record["rewritten_preview"] = replacement[:400]
            record["reason"] = ""
            changed_any = True
        if limits_payload["model_calls"]["reached"]:
            for record in records:
                if record["status"] != "fixed" and "left unrepaired:" not in str(
                    record.get("reason") or ""
                ):
                    record["reason"] = (
                        "left unrepaired: the "
                        + str(CONTENT_REPAIR_MAX_CALLS)
                        + "-model-call limit for the content-repair step was reached"
                    )
            break
        if not changed_any:
            break
    if budget is not None:
        limits_payload["model_calls"] = budget.to_dict()
    for record in records:
        if record["status"] != "fixed" and not record["reason"]:
            record["reason"] = "no rewrite applied"
    return tex, records


def _post_write_consistency_review(
    ctx: Any,
    config: dict,
    output_dir: str,
    tex: str,
    results: dict,
    data_report: dict,
    tables_result: dict,
    log: LogFn,
) -> tuple[str, dict]:
    """Run the section 2.6 review once and rewrite what it can fix.

    Returns (new_tex, record). The record is what run_status.json carries:
    {ran, why, error, model, max_tokens, truncated, n_findings, n_fixed,
    n_logged, findings[]}.
    """
    cfg = _consistency_config(config)
    record: dict[str, Any] = {
        "ran": False,
        "why": "",
        "error": None,
        "model": None,
        "max_tokens": cfg["max_tokens"],
        "truncated": False,
        "n_findings": 0,
        "n_fixed": 0,
        "n_logged": 0,
        "findings": [],
    }
    if not cfg["enabled"]:
        record["why"] = "disabled by verification.consistency_review.enabled"
        return tex, record
    v7_cfg = (config or {}).get("v7")
    v7_mf = v7_cfg.get("micro_falsifier") if isinstance(v7_cfg, dict) else None
    if isinstance(v7_mf, dict) and bool(v7_mf.get("enabled", False)):
        record["why"] = "disabled because v7.micro_falsifier.enabled is true"
        return tex, record
    budget = _ConsistencyCallBudget(CONTENT_REPAIR_MAX_CALLS)
    try:
        setattr(ctx, "_consistency_call_budget", budget)
    except Exception:  # noqa: BLE001 - a read-only ctx keeps the old path
        pass
    limit_records: dict[str, Any] = {}
    try:
        checklist = _load_consistency_checklist(config)
        evidence = _build_consistency_evidence(
            ctx, config, output_dir, results, data_report, tables_result
        )
        prompt = _build_consistency_prompt(tex, evidence, checklist)
        raw = _consistency_raw_response(ctx, config, prompt, log)
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal
        record["error"] = type(exc).__name__ + ": " + str(exc)
        log("Finalize (c2): consistency review could not run: " + record["error"])
        return tex, record
    record["model"] = raw.get("model")
    record["max_tokens"] = raw.get("max_tokens") or cfg["max_tokens"]
    if raw.get("truncated"):
        record["ran"] = True
        record["truncated"] = True
        record["why"] = (
            "the review response was cut off at the "
            + str(record["max_tokens"])
            + "-token ceiling; it was discarded, not used"
        )
        log(
            "Finalize (c2): consistency review TRUNCATED at "
            + str(record["max_tokens"])
            + " tokens; recorded (advisory), its content was not used"
        )
        return tex, record
    if raw.get("error"):
        record["error"] = raw["error"]
        log("Finalize (c2): consistency review did not complete: " + record["error"])
        return tex, record
    findings, parse_error = _parse_consistency_findings(raw.get("text"))
    record["ran"] = True
    if parse_error:
        record["error"] = parse_error
        log("Finalize (c2): consistency review unusable: " + parse_error)
        return tex, record
    record["n_findings"] = len(findings)
    rewriter = _make_consistency_rewriter(ctx, config, log)
    try:
        tex, records = _apply_consistency_rewrites(
            tex, findings, rewriter, config, log,
            limits=limit_records, budget=budget,
        )
    finally:
        try:
            setattr(ctx, "_consistency_call_budget", None)
        except Exception:  # noqa: BLE001 - a read-only ctx keeps the old path
            pass
    fixed = [item for item in records if item["status"] == "fixed"]
    logged = [item for item in records if item["status"] != "fixed"]
    record["findings"] = records
    record["n_fixed"] = len(fixed)
    record["n_logged"] = len(logged)
    record["rewrite_limits"] = limit_records
    record["n_unrepaired_by_limit"] = sum(
        1
        for item in records
        if item["status"] != "fixed"
        and "left unrepaired:" in str(item.get("reason") or "")
    )
    if any(item["code"] == "figure_caption_mismatch" for item in records):
        # The owner's one exception: an observed figure/caption disagreement
        # from the review is the same fail-closed fact the deterministic
        # figure contract reports.
        record["figure_caption_mismatch"] = True
    if fixed:
        with open(os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8") as fh:
            fh.write(tex)
    log(
        "Finalize (c2): consistency review: "
        + str(len(records))
        + " finding(s), "
        + str(len(fixed))
        + " fixed by targeted rewrite, "
        + str(len(logged))
        + " logged"
    )
    return tex, record


# ---------------------------------------------------------------------------
# (d) the release compile, and (e) the diagnostic render
# ---------------------------------------------------------------------------


def _numbers_key_prefixes_for_pdf(run_dir: str) -> tuple[str, ...]:
    """Key roots for the PDF raw-key scan, from the regenerated numbers.tex."""
    try:
        from src.pdf_integrity import key_prefixes

        return key_prefixes(_numbers_tex_keys(run_dir))
    except Exception:  # noqa: BLE001 - the default prefixes still scan
        return ()


def _paragraph_units(text: str) -> list[str]:
    return [item for item in (text or "").split("\n\n")]


def _paragraph_marker(paragraph: str) -> str:
    marker = _fingerprint_normalise(paragraph)[:120]
    return marker


def _paragraph_edit(
    before_text: str, after_text: str, context: str
) -> Optional[dict[str, Any]]:
    """The changed paragraph pair whose after-side introduced the error line.

    Phase 1h section 3 (J24): the 1g fallback reverted by paragraph INDEX across
    two differently-split lists, so it could revert the wrong paragraph. Here
    the blamed step's own before/after is diffed at paragraph granularity and
    only the changed paragraph that carries the error context is reverted.
    """
    import difflib

    before_paragraphs = _paragraph_units(before_text)
    after_paragraphs = _paragraph_units(after_text)
    matcher = difflib.SequenceMatcher(
        a=before_paragraphs, b=after_paragraphs, autojunk=False
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if context and tag == "delete":
            # A deleted paragraph can carry the error line only in the old text;
            # deleting more text cannot introduce a LaTeX error, so skip.
            continue
        new_block = after_paragraphs[j1:j2]
        old_block = before_paragraphs[i1:i2]
        for offset, paragraph in enumerate(new_block):
            if context and context not in _fingerprint_normalise(paragraph):
                continue
            return {
                "op": tag,
                "before_paragraph": old_block[offset] if offset < len(old_block) else "",
                "after_paragraph": paragraph,
            }
    return None


def _apply_paragraph_revert(
    current: str, before_paragraph: str, after_paragraph: str
) -> tuple[str, list]:
    """Replace the one matching paragraph of current with its pre-edit version."""
    current_paragraphs = _paragraph_units(current)
    marker = _paragraph_marker(after_paragraph)
    if not marker:
        return current, []
    for position, candidate in enumerate(current_paragraphs):
        if marker and marker in _fingerprint_normalise(candidate):
            current_paragraphs[position] = before_paragraph
            return "\n\n".join(current_paragraphs), [
                {"kind": "reverted_paragraph", "paragraph": position}
            ]
    return current, []


def _style_pass_record_after_fallback(output_dir: str, log: LogFn) -> dict:
    """Rewrite style_pass.json after a compile fallback: say what survived.

    Phase 1g 2.2: the style record may not keep rolled_back=false and a
    composite measured on text that is not the released text.  The surviving
    accepted rewrites are recomputed against paper.tex; the record names the
    text it measured.
    """
    path = os.path.join(output_dir, "style_pass.json")
    record = _read_json(path)
    if not isinstance(record, dict) or not record:
        return {}
    released = _fingerprint_normalise(_read_text(os.path.join(output_dir, "paper.tex")) or "")
    accepted = [item for item in (record.get("paragraphs") or []) if isinstance(item, dict) and item.get("accepted")]
    surviving = 0
    for item in accepted:
        value = _fingerprint_normalise(str(item.get("after") or ""))
        if value and value in released:
            surviving += 1
    record["rolled_back"] = True
    record["rollback"] = {
        "applied": True,
        "reason": "the release compile failed after earlier rewrites; the diagnosed edit was removed, not blindly restored",
    }
    record["released_rewrites_surviving"] = surviving
    record["composite_after_measured_on"] = (
        "paper.tex (the released text after the compile fallback: "
        + str(surviving) + " of " + str(len(accepted)) + " accepted rewrites survive)"
    )
    try:
        _write_json(path, record)
    except OSError as exc:  # noqa: BLE001 - a record write never loses the paper
        log("Finalize (d): could not rewrite style_pass.json: " + str(exc))
    return record


def _diagnose_compile_failure(output_dir: str, chain: Any, consistency: dict, log: LogFn) -> tuple[dict, dict]:
    """Phase 1g 2.2: find the blamed step and remove only that edit.

    The 1f fallback restored a pre-consistency source, discarding the style
    pass, the labels and the consistency fixes in one step and recording a
    false reason.  Here the chain's recorded outputs are used instead:

    1. read the real LaTeX errors from the failed log;
    2. for a leaked bracket placeholder, remove the leaked token (the token IS
       the introduced defect) and blame the step whose snapshot introduced it;
    3. for any other error, find the first step whose recorded output contains
       the error's source line, diff that step's input/output at paragraph
       granularity, and revert only the paragraph that introduced it.

    The recovered source is recompiled once.  The record names the blamed step,
    the errors before/after and the discarded fingerprints.  It never restores
    a stored check result or a stored source.
    """
    from src.latex_repair import compile_and_repair, parse_log_errors

    record: dict = {
        "attempted": True,
        "applied": False,
        "blamed_step": None,
        "errors_before": 0,
        "errors_after": 0,
        "actions": [],
        "discarded_fingerprints": [],
        "reason": "",
    }
    log_path = os.path.join(output_dir, "paper.log")
    log_text = _read_text(log_path) or ""
    try:
        errors = parse_log_errors(log_text, limit=40)
    except Exception:  # noqa: BLE001 - an unreadable log is recorded, not guessed
        errors = []
    record["errors_before"] = len(errors)
    current = _read_text(os.path.join(output_dir, "paper.tex")) or ""
    if not errors:
        record["reason"] = "the failed compile left no parseable LaTeX error"
        return record, {}

    # The chain's recorded outputs: the Writer-stage copy first, then every
    # step's recorded output in chain order. The step that introduced each
    # error is found by bisecting these recordings (first recording that
    # contains the error's source line); the paragraph removed is the one the
    # blamed step's own before/after diff changed, never a paragraph chosen by
    # an index that assumes the two lists split the same way.
    snapshots: list[tuple[str, str]] = []
    stage_copy = os.path.join(output_dir, "paper_writer_stage.tex")
    if os.path.exists(stage_copy):
        snapshots.append(("writer_stage", _read_text(stage_copy) or ""))
    steps_dir = os.path.join(output_dir, "chain_steps")
    try:
        names = sorted(
            name for name in os.listdir(steps_dir) if name.endswith(".tex")
        )
    except OSError:
        names = []
    for index, name in enumerate(names):
        step = chain.steps[index]["step"] if index < len(chain.steps) else name
        snapshots.append((str(step), _read_text(os.path.join(steps_dir, name)) or ""))

    current_source = current
    repair = None
    iteration = 0
    remaining_errors = list(errors)
    while remaining_errors and iteration < 3:
        iteration += 1
        iteration_actions: list[dict] = []
        for error in remaining_errors:
            message = str(error.get("message") or "")
            context = _fingerprint_normalise(str(error.get("context") or ""))
            # pdflatex prints a long source line as "l.N ...tail": the leading
            # ellipsis is not part of the source, and the tail may be cut
            # mid-word. Strip it and allow a short fragment to match.
            context = context.lstrip(".").strip()
            fragments: list[str] = []
            if context:
                fragments.append(context)
                if len(context) > 60:
                    fragments.append(context[-60:])
                    fragments.append(context[:60])
            else:
                # A leaked rewrite placeholder is identified by its character.
                if "27e6" in message.lower():
                    fragments = ["\u27e6"]
                elif "27e7" in message.lower():
                    fragments = ["\u27e7"]
            blamed_index = None
            blamed_fragment = ""
            for fragment in fragments:
                if not fragment:
                    continue
                for position in range(1, len(snapshots)):
                    if fragment in _fingerprint_normalise(snapshots[position][1]):
                        blamed_index = position
                        blamed_fragment = fragment
                        break
                if blamed_index is not None:
                    break
            if blamed_index is None:
                continue
            context = blamed_fragment
            blamed_step = snapshots[blamed_index][0]
            edit = _paragraph_edit(
                snapshots[blamed_index - 1][1], snapshots[blamed_index][1], context
            )
            if edit is None:
                continue
            current_source, actions = _apply_paragraph_revert(
                current_source,
                str(edit.get("before_paragraph") or ""),
                str(edit.get("after_paragraph") or ""),
            )
            if not actions:
                continue
            for action in actions:
                action["blamed_step"] = blamed_step
                action["edit_op"] = edit.get("op")
            iteration_actions.extend(actions)
            record["blamed_step"] = record["blamed_step"] or blamed_step
            record["blamed_index"] = blamed_index
        if not iteration_actions:
            break
        record["actions"].extend(iteration_actions)
        try:
            with open(
                os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
            ) as fh:
                fh.write(current_source)
        except OSError as exc:  # noqa: BLE001
            record["reason"] = "could not write the recovered source: " + str(exc)
            return record, {}
        repair = compile_and_repair(output_dir, log_fn=log)
        record["errors_after"] = int(repair.errors_after)
        record["applied"] = bool(repair.clean)
        if repair.clean:
            record["reason"] = (
                "diagnosed step "
                + str(record["blamed_step"])
                + " introduced the LaTeX error(s); only that paragraph edit was "
                "removed and the source recompiled clean"
            )
            break
        current_source = _read_text(os.path.join(output_dir, "paper.tex")) or current_source
        try:
            remaining_errors = parse_log_errors(
                _read_text(os.path.join(output_dir, "paper.log")) or "", limit=40
            )
        except Exception:  # noqa: BLE001 - an unreadable log ends the diagnosis
            remaining_errors = []

    if not record["actions"]:
        record["reason"] = (
            "no recorded step's edit explained the remaining LaTeX error(s); "
            "nothing was reverted"
        )
        return record, {}
    if not record["applied"]:
        record["reason"] = (
            "the diagnosed paragraph edit(s) were removed but the compile is "
            "still not clean"
        )
    released = _fingerprint_normalise(
        _read_text(os.path.join(output_dir, "paper.tex")) or ""
    )
    record["discarded_fingerprints"] = [
        {
            "step": item.get("step"),
            "kind": item.get("kind"),
            "preview": item.get("preview"),
        }
        for item in chain.fingerprints
        if item.get("text")
        and not _fingerprint_contains(released, item["text"])[0]
    ]
    if record["applied"]:
        _style_pass_record_after_fallback(output_dir, log)
        log(
            "Finalize (d): compile fallback removed only the diagnosed paragraph "
            "edit(s); "
            + str(record["errors_before"])
            + " error(s) before, "
            + str(record["errors_after"])
            + " after, blamed step "
            + str(record["blamed_step"])
        )
    return record, {
        "clean": bool(record["applied"]),
        "repair": repair.to_dict() if repair is not None else {},
        "errors_after": int(record["errors_after"]),
        "paper_tex_sha256_after": _sha256_text(
            _read_text(os.path.join(output_dir, "paper.tex")) or ""
        ),
    }


def _apply_compile_fallback_record(
    compiled: dict[str, Any], fallback: dict[str, Any], recovered: dict[str, Any]
) -> dict[str, Any]:
    """Merge a successful diagnosed fallback into the compile record (J21).

    The release decision reads the LAST compile: errors_after and clean must be
    the recompiled values, and the nested repair record must be the recompile's
    repair, not the pre-fallback one. The fallback record itself is kept.
    """
    updated = dict(compiled or {})
    updated["errors_after"] = int(recovered.get("errors_after") or 0)
    updated["clean"] = bool(recovered.get("clean"))
    updated["fallback"] = fallback
    repair = recovered.get("repair")
    if isinstance(repair, dict) and repair:
        updated["repair"] = repair
    updated["last_compile"] = {
        "source": "compile_fallback",
        "errors_after": updated["errors_after"],
        "clean": updated["clean"],
        "paper_tex_sha256_after": recovered.get("paper_tex_sha256_after"),
    }
    return updated


def _source_artifact_hashes(output_dir: str) -> dict[str, str]:
    """sha256 of the files the release compile reads (artifact identity).

    The release decision must describe one consistent set of bytes: if a step
    rewrites paper.tex or references.bib after the compile, the compile record
    and its paper.log no longer describe the released source.  Recording these
    hashes lets finalize detect that and recompile (round-3 unresolved_reference
    paired a stale log with the fresh citation-repaired sources).
    """
    hashes: dict[str, str] = {}
    for name in ("paper.tex", "references.bib", "numbers.tex"):
        text = _read_text(os.path.join(output_dir, name))
        hashes[name] = _sha256_text(text) if isinstance(text, str) else ""
    return hashes


def _sources_changed_since_compile(compile_record: dict, output_dir: str) -> bool:
    """True when paper.tex/references.bib differ from what the compile read."""
    recorded = (compile_record or {}).get("input_hashes")
    if not isinstance(recorded, dict) or not recorded:
        return False
    current = _source_artifact_hashes(output_dir)
    for name in ("paper.tex", "references.bib"):
        if recorded.get(name) != current.get(name):
            return True
    return False


def _replan_tall_tables(output_dir: str, chain: Any, log: LogFn) -> dict:
    """Set a table float LaTeX calls too large one planned size smaller.

    The fix trial (2026-11-10), src.table_height_repair. The step joins the
    hash chain only when paper.log reports such a float, so a run without one
    has exactly the chain it had before. It claims a change only when it wrote
    paper.tex. A failure here is recorded and never loses the paper: the
    release battery's table_overflow still reads the last compile.
    """
    quiet = {
        "ran": True, "n_overflowing_table_floats": 0, "n_replanned": 0,
        "paper_tex_changed": False, "tables": [],
    }
    try:
        from src.table_height_repair import (
            overflowing_table_floats,
            replan_overflowing_tables,
        )

        tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        if not overflowing_table_floats(output_dir, tex):
            return quiet
    except Exception as exc:  # noqa: BLE001 - a layout repair never loses the paper
        return {"ran": False, "error": type(exc).__name__ + ": " + str(exc)}
    chain.begin()
    try:
        record = replan_overflowing_tables(output_dir)
    except Exception as exc:  # noqa: BLE001 - recorded; the chain step still closes
        record = {
            "ran": False, "error": type(exc).__name__ + ": " + str(exc),
            "paper_tex_changed": False,
        }
    chain.end(
        "table_height_replan",
        reported_changes=1 if record.get("paper_tex_changed") else 0,
        detail={
            "n_overflowing_table_floats": record.get("n_overflowing_table_floats"),
            "n_replanned": record.get("n_replanned"),
            "tables": record.get("tables"),
            "error": record.get("error"),
        },
        removal_reason=(
            "the table height step wrapped the tabular of a float LaTeX "
            "reported as too large for the page"
        ),
    )
    if record.get("n_replanned"):
        log(
            "Finalize (d1): table height: LaTeX reported "
            + str(record.get("n_overflowing_table_floats"))
            + " table float(s) too large for the page; set "
            + str(record.get("n_replanned"))
            + " one planned size smaller ("
            + ", ".join(
                str(item.get("display_id")) + " -> " + str(item.get("to"))
                for item in record.get("tables") or []
                if item.get("action") == "set_smaller"
            )
            + ")"
        )
    elif record.get("n_overflowing_table_floats"):
        log(
            "Finalize (d1): table height: LaTeX reported "
            + str(record.get("n_overflowing_table_floats"))
            + " table float(s) too large for the page; none could be set smaller"
        )
    return record


def _compile_release(run_dir: str, config: dict, log: LogFn) -> dict:
    """Compile once. This run's paper.pdf is the release; the earlier one is not.

    The pre-finalize PDF is captured before the compile. If its extracted
    text differs from the released PDF's, it is saved as
    paper_diagnostic.pdf -- a diagnostic file that no reader can mistake for
    the release. The released paper.pdf is always the pipeline's own output.
    """
    before_pdf = os.path.join(run_dir, "paper.pdf")
    before_bytes: Optional[bytes] = None
    before_text: Optional[str] = None
    before_sha = _sha256_file(before_pdf)
    if os.path.exists(before_pdf):
        try:
            before_text, _pages = _extract_pdf_text(before_pdf)
        except Exception as exc:  # noqa: BLE001 - a check may not lose the render
            log("Finalize (e): pre-finalize PDF text could not be read: " + str(exc))
        try:
            with open(before_pdf, "rb") as fh:
                before_bytes = fh.read()
        except OSError:
            before_bytes = None

    from src.latex_repair import compile_and_repair

    # Round 3: expose the exact bytes the compile consumed so a caller can
    # recompile when a later step rewrites them (the release decision must not
    # pair a stale paper.log with fresh artifacts).
    input_hashes = _source_artifact_hashes(run_dir)
    repair = compile_and_repair(run_dir, log_fn=log)
    released_pdf = os.path.join(run_dir, "paper.pdf")
    result: dict[str, Any] = {
        "released_pdf": released_pdf,
        "pdf_sha256": _sha256_file(released_pdf),
        "pre_finalize_pdf_sha256": before_sha,
        "input_hashes": input_hashes,
        "source_hashes_after_compile": _source_artifact_hashes(run_dir),
        "sources_changed_during_compile": (
            input_hashes != _source_artifact_hashes(run_dir)
        ),
        "pages": 0,
        "errors_before": repair.errors_before,
        "errors_after": repair.errors_after,
        "rounds": repair.rounds,
        # Phase 1j batch 35: a sentence the jargon pass removed whole at this
        # compile, with its text (the writer-stage compile's go to
        # deleted_sentences through the orchestrator).
        "deleted_echoes": list(getattr(repair, "deleted_echoes", []) or []),
        "reference_errors": repair.reference_errors,
        "clean": repair.clean,
        "diagnostic_pdf": None,
        "differs_from_pre_finalize": False,
        "repair": repair.to_dict(),
    }

    after_text: Optional[str] = None
    if os.path.exists(released_pdf):
        try:
            after_text, pages = _extract_pdf_text(released_pdf)
            result["pages"] = pages
        except Exception as exc:  # noqa: BLE001 - a check may not lose the render
            result["pdf_text_error"] = type(exc).__name__ + ": " + str(exc)
    if after_text is not None:
        try:
            with open(
                os.path.join(run_dir, "paper_final.txt"), "w", encoding="utf-8"
            ) as fh:
                fh.write(after_text)
        except OSError:
            pass

    differs = (
        before_bytes is not None
        and before_text is not None
        and after_text is not None
        and before_text.strip() != after_text.strip()
    )
    if differs:
        diagnostic = os.path.join(run_dir, "paper_diagnostic.pdf")
        try:
            with open(diagnostic, "wb") as fh:
                fh.write(before_bytes or b"")
            result["diagnostic_pdf"] = diagnostic
            result["differs_from_pre_finalize"] = True
            log(
                "Finalize (e): the render already on disk differs from the "
                "released PDF; saved the earlier render as "
                "paper_diagnostic.pdf (diagnostic only, never a release)"
            )
        except OSError as exc:  # noqa: BLE001
            log("Finalize (e): could not save paper_diagnostic.pdf: " + str(exc))
    else:
        log(
            "Finalize (e): released PDF is the pipeline's own render of the "
            "final artifacts"
        )

    log(
        "Finalize (d): compiled paper.tex once: "
        + str(repair.errors_after)
        + " LaTeX error(s) after repair ("
        + str(repair.errors_before)
        + " before, "
        + str(repair.rounds)
        + " repair round(s)), "
        + str(result["pages"])
        + " page(s)"
    )
    return result


def _pdf_integrity(run_dir: str, log: LogFn) -> dict:
    """The PDF-text check on the released artifact, after finalize's compile."""
    try:
        from src.pdf_integrity import check_pdf

        checked = check_pdf(
            os.path.join(run_dir, "paper.pdf"),
            log_path=os.path.join(run_dir, "paper.log"),
            prefixes=_numbers_key_prefixes_for_pdf(run_dir),
        )
        payload = checked.to_dict()
        if not payload.get("ok"):
            log(
                "Finalize (c): PDF integrity: "
                + str(payload.get("raw_key_occurrences", 0))
                + " raw key string(s), "
                + str(payload.get("placeholder_refs", 0))
                + " '??', "
                + str(len(payload.get("undefined_references") or []))
                + " undefined reference(s)"
            )
        return payload
    except Exception as exc:  # noqa: BLE001 - an unreadable PDF is a finding
        return {
            "ok": False,
            "text_extraction_error": type(exc).__name__ + ": " + str(exc),
        }


# ---------------------------------------------------------------------------
# The entry point
# ---------------------------------------------------------------------------




_TABLE_ENVIRONMENT = re.compile(
    r"\\(begin|end)\{(?:tabular\*?|tabularx|longtable|array)\}"
)


def _inside_table_environment(text: str, position: int) -> bool:
    """Whether a position lies between a table environment's begin and its end."""
    depth = 0
    for found in _TABLE_ENVIRONMENT.finditer(text, 0, position):
        depth = depth + 1 if found.group(1) == "begin" else max(0, depth - 1)
    return depth > 0


def _repair_unknown_val_keys(
    tex: str, output_dir: str, log: LogFn
) -> tuple[str, dict[str, Any]]:
    """Replace \val keys numbers.tex never defines (compile errors).

    The revision writer can introduce variable names as \val{X1SES}; numbers.tex
    only defines artifact paths, so the release compile fails with "Unknown
    number key". A variable-name key is rendered as a variable name; any other
    unknown key is dropped and counted for the report. Deterministic: the
    sentence glue is unchanged and the unknown is never turned into a number.
    """
    # First close a al command that some rewrite left unterminated: TeX then
    # scans to EOF ("File ended while scanning use of al") and kills the
    # compile, cascading into undefined citations. The key argument is known to
    # end at a sentence boundary; close it there so the unknown-key repair below
    # can drop it like any other unknown key.
    balanced: list[str] = []
    index = 0
    unclosed = 0
    while True:
        start = tex.find("\\val{", index)
        if start == -1:
            balanced.append(tex[index:])
            break
        balanced.append(tex[index:start])
        depth = 0
        cursor = start + 4
        while cursor < len(tex):
            if tex[cursor] == "{":
                depth += 1
            elif tex[cursor] == "}":
                depth -= 1
                if depth == 0:
                    break
            cursor += 1
        if cursor >= len(tex):
            # Unclosed: cut the argument at the first period+space (sentence
            # boundary) or newline, then close it.
            cut = len(tex)
            for pattern in (r"(?<=\w)\.\s", r"\n"):
                match = re.search(pattern, tex[start + 4:])
                if match:
                    cut = min(cut, start + 4 + match.start() + 1)
            balanced.append(tex[start:cut].rstrip(" .,;") + "}")
            unclosed += 1
            index = cut
        else:
            balanced.append(tex[start:cursor + 1])
            index = cursor + 1
    tex = "".join(balanced)
    defined = set(_numbers_tex_keys(output_dir))
    record: dict[str, Any] = {
        "replaced_variable": 0,
        "dropped": 0,
        "keys": [],
        "unclosed_closed": unclosed,
        "restored": 0,
        "restored_keys": [],
    }
    if not defined:
        return tex, record

    # The fix trial (2026-11-13). A value macro whose backslash was written
    # twice ("\\val{key}") is a line break followed by plain text, so the
    # Writer's stage escapes the key's underscores, and the pattern below then
    # reads the second backslash's macro as an unknown key and drops it: the
    # first backslash stays and the value is gone (dev round 97, x1mtheff_itr:
    # "([\, 0.74], 8,463 students)" for an interval whose lower end the record
    # holds). When the key, with its escaped underscores read as underscores,
    # is one numbers.tex defines, the macro is restored instead. Exactly two
    # backslashes, not three ("\\" then "\val{...}" is a row end followed by a
    # macro and is left alone); a key numbers.tex does not define is left to
    # the repair below, as before. Inside a table environment the two
    # backslashes may be a row's end, so nothing is restored there.
    def _restore(match: re.Match[str]) -> str:
        key = match.group(1).replace("\\_", "_").strip()
        if key not in defined:
            return match.group(0)
        if _inside_table_environment(match.string, match.start()):
            return match.group(0)
        record["restored"] += 1
        record["restored_keys"].append(key)
        return "\\val{" + key + "}"

    tex = re.sub(r"(?<!\\)\\\\val\{([^{}]+)\}", _restore, tex)
    if record["restored"]:
        log(
            "Finalize (c0): restored "
            + str(record["restored"])
            + " \\val macro(s) written with two backslashes: "
            + ", ".join(record["restored_keys"][:8])
        )

    from src import registry_resolver as _rr_fin_b67

    gen_val_active = _rr_fin_b67.active() is not None

    def _inside_math_before(src: str, pos: int) -> bool:
        para_sep = list(re.finditer(r"\n[ \t]*\n", src[:pos]))
        p_start = para_sep[-1].end() if para_sep else 0
        prefix = re.sub(r"(?<!\\)(?:\\\\)*%[^\n]*", "", src[p_start:pos])
        if len(re.findall(r"\\\(", prefix)) > len(re.findall(r"\\\)", prefix)):
            return True
        if len(re.findall(r"\\\[", prefix)) > len(re.findall(r"\\\]", prefix)):
            return True
        prefix = re.sub(r"(?<!\\)(?:\\\\)*\$\$.*?(?<!\\)(?:\\\\)*\$\$", " ", prefix, flags=re.DOTALL)
        if re.search(r"(?<!\\)(?:\\\\)*\$\$", prefix):
            return True
        n_dollars = len(re.findall(r"(?<!\\)(?:\\\\)*\$", prefix))
        return (n_dollars % 2) == 1

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1).strip()
        if key in defined:
            return match.group(0)
        record["keys"].append(key)
        if re.match(r"^[A-Z][A-Z0-9_]{1,}$", key):
            record["replaced_variable"] += 1
            return "\\varname{" + key + "}"
        if gen_val_active and key == "2":
            m_start = match.start()
            if m_start > 0 and match.string[m_start - 1] in ("R", "r"):
                record["superscript_restored"] = int(record.get("superscript_restored", 0)) + 1
                return "^{2}" if _inside_math_before(match.string, m_start) else "\\textsuperscript{2}"
            if m_start >= 2 and match.string[m_start - 2 : m_start] in ("R$", "r$"):
                record["superscript_restored"] = int(record.get("superscript_restored", 0)) + 1
                return "\\textsuperscript{2}"
        record["dropped"] += 1
        return ""

    repaired = re.sub(r"\\val\{([^{}]+)\}", _replace, tex)
    if record["keys"]:
        log(
            "Finalize (c0): repaired "
            + str(len(record["keys"]))
            + " undefined \\val key(s): "
            + ", ".join(record["keys"][:8])
        )
    return repaired, record


_SOFTWARE_TALK_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    # Ordered, longest first. The Phase 1e table rewrote "the econml library"
    # to "the the heterogeneous-effect estimator library" and "\emph{the DoWhy}"
    # to "\emph{the sensitivity analysis}" (H7): a package name sits inside a
    # noun phrase, so the replacement has to own the whole phrase, not the name.
    (
        r"\bthe\s+DoWhy\s+refuters\b",
        "the sensitivity refututation analyses",
    ),
    (r"\bDoWhy\s+refuters\b", "sensitivity refutation analyses"),
    (
        r"\bthe\s+DoWhy\b(?:\s+(?:library|package|module))?\s+"
        r"(was|is|were|are)\s+unavailable\b",
        r"the sensitivity analysis \1 unavailable",
    ),
    (
        r"\bthe\s+econml\b(?:\s+(?:library|package|module))?\s+"
        r"(was|is|were|are)\s+unavailable\b",
        r"the heterogeneous-effect estimator \1 unavailable",
    ),
    (r"\bthe\s+DoWhy\s+module\b", "the sensitivity analysis"),
    (r"\bDoWhy\s+module\b", "the sensitivity analysis"),
    (r"\bthe\s+econml\s+package\b", "the heterogeneous-effect estimator"),
    (r"\beconml\s+package\b", "the heterogeneous-effect estimator"),
    (r"\bthe\s+econml\s+module\b", "the heterogeneous-effect estimator"),
    (r"\beconml\s+module\b", "the heterogeneous-effect estimator"),
    (r"\bdowhy\s+module\b", "the sensitivity analysis"),
    (r"\b(?:DoWhy|dowhy)\b", "the sensitivity analysis"),
    (r"\beconml\b", "the heterogeneous-effect estimator"),
    # Library/package/module names left after the phrases above: drop the noun
    # rather than leave "the X library was unavailable" as a dangling noun.
    (
        r"\b(?:library|package|module)\s+(?:was|is|were|are)\s+unavailable\b",
        "could not be run in this environment",
    ),
    (r"\bmodule\s+was\s+unavailable\b", "could not be run in this environment"),
    (r"\bplacebo_treatment_refuter\b", "placebo-treatment refutation"),
    (r"\brandom_common_cause\b", "random-common-cause refutation"),
    (r"\bdata_subset_refuter\b", "data-subset refutation"),
    (r"\badd_unobserved_common_cause\b", "unobserved-confounding refutation"),
    # Phase 1g 7.2 I36: the unanchored error/exception and Traceback rules
    # were removed; the runtime message is removed only inside a tool-error
    # span by src/prose_sanitizer.py (the two I36 prose sentences are left
    # byte-identical).
)


#: Deterministic repairs for the substitution's own grammar. H7: the Phase 1e
#: sanitizer produced "The the heterogeneous-effect estimator library was
#: unavailable" and "\emph{the sensitivity analysis} library" -- a doubled
#: article and a determiner inside \emph. These run after the table.
_SOFTWARE_TALK_GRAMMAR: tuple[tuple[str, str], ...] = (
    # "the the X" / "The the X" -> one article (keeps the capitalisation).
    (r"\b([Tt]he)\s+the\s+", r"\1 "),
    (r"\bthe\s+(The|A|An)\s+", r"the "),
    # "\emph{the X}" -> "\emph{X}": a determiner inside an emphasis group is
    # what the owner called out; the phrase reads with the surrounding article.
    (r"\\emph\{the\s+([^}]*)\}", r"\\emph{\1}"),
    # "\emph{the X} library" leaks a determiner too.
    (r"\\emph\{(?:a|an)\s+([^}]*)\}", r"\\emph{\1}"),
    # "the X library was unavailable" left over from an article the table kept.
    (
        r"\bthe\s+([a-z-]+(?:\s+[a-z-]+)?)\s+(?:library|package|module)\b",
        r"the \1",
    ),
)


def _sanitise_software_talk(tex: str, log: LogFn) -> tuple[str, int]:
    r"""Remove package names / refuter identifiers from reader prose.

    Phase 1h section 3 (J3/H14): the scrub body lives in
    src.latex_repair.sanitise_software_talk, which never rewrites inside a
    protected span (\val{}, \ref{}, \label{}, citation keys), keeps package
    names in the Software paragraph, and has the "refututation" typo fixed.
    This wrapper keeps the finalize call site and its (text, count) contract,
    and a scrub that cannot run never loses the paper: the fail-closed
    code_identifier_in_prose check still sees any identifier that survives.
    """
    try:
        from src.latex_repair import sanitise_software_talk as _scrub

        return _scrub(tex, log)
    except Exception as exc:  # noqa: BLE001 - a repair failure never loses the paper
        log(
            "Finalize (c0): software-name scrub unavailable: "
            + type(exc).__name__
            + ": "
            + str(exc)
        )
        return tex, 0


def _drop_runtime_count_keys(
    tex: str, output_dir: str, log: LogFn
) -> tuple[str, dict[str, Any]]:
    r"""Take out a count key the Writer put where a runtime's version belongs.

    "All estimation was carried out in R \val{data_report.analytic_n} ..."
    prints as "R 19,086" (four of the 61 recorded 1j papers).  The rule and
    its limits are src.latex_repair.drop_count_key_after_runtime_name's; which
    keys are counts is read from the run's own numbers.tex.  A repair that
    cannot run never loses the paper.
    """
    record: dict[str, Any] = {"removed": []}
    try:
        from src.latex_repair import (
            count_keys_of_numbers_tex,
            drop_count_key_after_runtime_name,
        )

        numbers_tex = _read_text(os.path.join(output_dir, "numbers.tex")) or ""
        new_tex, removed = drop_count_key_after_runtime_name(
            tex, count_keys_of_numbers_tex(numbers_tex)
        )
    except Exception as exc:  # noqa: BLE001 - a repair failure never loses the paper
        log(
            "Finalize (b5): count key after a runtime's name not checked: "
            + type(exc).__name__
            + ": "
            + str(exc)
        )
        return tex, record
    if removed:
        record["removed"] = removed
        log(
            "Finalize (b5): took out "
            + str(len(removed))
            + " count key(s) printed where a runtime's version belongs: "
            + ", ".join(str(item.get("key")) for item in removed)
        )
    return new_tex, record


def _ensure_evalue_citation(
    tex: str, output_dir: str, log: LogFn
) -> tuple[str, dict[str, Any]]:
    r"""Cite the E-value method when the paper uses an E-value.

    The owner's fact citation_outside_bibliography requires an author-year
    citation in the text to have a bibliography entry. The E-value is a named
    method: when the paper discusses it without citing its source and the
    bibliography already contains that work, a \parencite is inserted at the
    end of the first E-value sentence. Never invents a reference.
    """
    record: dict[str, Any] = {"inserted": 0, "key": None}
    bib_path = os.path.join(output_dir, "references.bib")
    try:
        bib = _read_text(bib_path) or ""
    except OSError:
        return tex, record
    key = None
    for match in re.finditer(r"@\w+\{([^,]+),", bib):
        candidate = match.group(1).strip()
        block = bib[match.start(): match.start() + 800].lower()
        if "vanderweele" in block and "ding" in block:
            key = candidate
            break
    if not key:
        # No verified source in the bibliography: an uncited E-value claim is
        # the citation_outside_bibliography fact. Drop the sentences that make
        # it (recorded), rather than print a method claim with no source.
        sentences = re.split(r"(?<=[.!?])\s+", tex)
        kept = [s for s in sentences if not re.search(r"\bE-?value\b", s, re.IGNORECASE)]
        dropped = len(sentences) - len(kept)
        if dropped:
            record["dropped_sentences"] = dropped
            log(
                "Finalize (c0): dropped "
                + str(dropped)
                + " E-value sentence(s): the method source is not in the "
                "bibliography (citation_outside_bibliography)"
            )
            tex = " ".join(kept)
        return tex, record
    if key in tex:
        return tex, record
    if not re.search(r"\bE-?value\b", tex):
        return tex, record
    pattern = re.compile(
        r"([^\n]*?\bE-?value\b[^\n]*?)\.(?=\s|$)", re.IGNORECASE
    )

    def _cite(match: re.Match[str]) -> str:
        record["inserted"] += 1
        record["key"] = key
        return match.group(1) + r" \parencite{" + key + "}."

    tex = pattern.sub(_cite, tex, count=1)
    if record["inserted"]:
        log(
            "Finalize (c0): inserted the E-value method citation ("
            + str(key)
            + ") after its first mention"
        )
    return tex, record




_BIBTEX_AUTHOR_RE = re.compile(r"(author\s*=\s*\{)(.*?)(\}\s*,)", re.DOTALL)
_CITE_COMMAND_RE = re.compile(r"\\([a-zA-Z]*cite[a-zA-Z]*)\*?((?:\[[^\]]*\])*)\{([^{}]*)\}")


def _normalise_bibtex_author_names(bib: str) -> tuple[str, list[str]]:
    r"""Repair author name fields bibtex/biber rejects (round-3).

    biber aborts an entry whose author has an empty comma part:
    "Engelhard, George,, Jr." -> ERROR Name ... has too many commas, skipping
    entry.  The entry then silently disappears from paper.bbl and the released
    PDF prints "?" for that citation, which the release path fails closed as
    unresolved_reference.  Round-3 psy_hsls/x1mtheff_itr/ho_pred all blocked on
    one such Crossref name (given field carried a trailing comma and the suffix
    was appended as a third comma part).

    The repair is lossless: an empty part means the suffix was appended after
    the given name, so the valid BibTeX three-part form "Last, Suffix, Given"
    is reconstructed.  Names with no comma problem are untouched.
    """
    fixed: list[str] = []

    def fix_name(name: str) -> str:
        # ONE canonical form shared with the other safety net (Lead round-3
        # arbitration): "von Last, Jr, First" (src.bibliography helper).
        from src.bibliography import canonical_bibtex_author_name

        canonical = canonical_bibtex_author_name(name)
        if canonical != str(name):
            fixed.append(canonical)
        return canonical

    def fix_field(match: re.Match) -> str:
        names = [item.strip() for item in re.split(r"\s+and\s+", match.group(2)) if item.strip()]
        return match.group(1) + " and ".join(fix_name(name) for name in names) + match.group(3)

    return _BIBTEX_AUTHOR_RE.sub(fix_field, str(bib or "")), fixed


def _drop_empty_citation_commands(tex: str) -> tuple[str, int]:
    r"""Remove empty citation slots so no compile can print an empty citation.

    Round-3 logs carried "Citation '' undefined": a citation command whose key
    list was empty (or had an empty token, e.g. "\textcite{a,}").  A released
    paper must never contain one; the command is reconstructed with the non-empty
    keys, and if none remain it is removed entirely.
    """
    removed = 0
    text = str(tex or "")
    # Phase 1j WP2: an empty NARRATIVE command (\textcite{}) stood where the
    # sentence's subject was; removing only the command leaves the verb ("...
    # show with ..."). Its whole sentence goes, last sentence first so earlier
    # offsets stay valid. An empty parenthetical command prints nothing and is
    # removed below as before.
    from src.citations import _NARRATIVE_CITE_RE, _delete_prose_span, _prose_span, sentence_spans

    empty_narrative = [
        match for match in _CITE_COMMAND_RE.finditer(text)
        if not [key for key in match.group(3).split(",") if key.strip()]
        and _NARRATIVE_CITE_RE.match(match.group(0))
    ]
    if empty_narrative:
        spans = sentence_spans(text)
        for match in reversed(empty_narrative):
            for start, end in spans:
                if start <= match.start() < end:
                    safe = _prose_span(text, start, end, match.start())
                    if safe is not None:
                        text = _delete_prose_span(text, safe[0], safe[1])
                        removed += 1
                    break

    def fix(match: re.Match) -> str:
        nonlocal removed
        keys = [key.strip() for key in match.group(3).split(",") if key.strip()]
        if not keys:
            removed += 1
            return ""
        # Re-add the command's leading backslash: the regex consumes it
        # outside the captured group, and dropping it turned every citation
        # into visible text ("textcite{key}") in the round-3 safety pass.
        rebuilt = "\\" + match.group(1) + match.group(2) + "{" + ", ".join(keys) + "}"
        if rebuilt != match.group(0):
            removed += 1
        return rebuilt

    return _CITE_COMMAND_RE.sub(fix, text), removed


def _remove_malformed_references(
    tex: str, output_dir: str, log: LogFn
) -> tuple[str, dict[str, Any]]:
    """Drop bibliography entries whose author list cannot be printed honestly.

    A record whose author metadata is broken (a single-letter family name, e.g.
    "& C., L. G.") becomes a reader-visible placeholder and trips the
    fail-closed placeholder_text fact. The honest fix is to remove the
    reference AND its citations (a citation with no source cannot stay), not to
    print invented author names. Recorded; the bibliography file is rewritten.
    """
    record: dict[str, Any] = {
        "dropped": [],
        "citations_removed": 0,
        "author_names_repaired": [],
        "empty_citations_removed": 0,
    }
    tex, empty_removed = _drop_empty_citation_commands(tex)
    record["empty_citations_removed"] = empty_removed
    bib_path = os.path.join(output_dir, "references.bib")
    try:
        bib = _read_text(bib_path) or ""
    except OSError:
        return tex, record
    if not bib:
        return tex, record
    # Round-3: repair biber-rejected names BEFORE the drop rule; losing a valid
    # cited source would be worse than the malformed comma.
    bib, repaired_names = _normalise_bibtex_author_names(bib)
    record["author_names_repaired"] = repaired_names
    entries: list[tuple[str, str, int, int]] = []
    for match in re.finditer(r"@\w+\s*\{([^,]+),", bib):
        start = match.start()
        depth = 0
        end = None
        for index in range(start, len(bib)):
            char = bib[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end:
            entries.append((match.group(1).strip(), bib[start:end], start, end))
    malformed = []
    for key, body, _start, _end in entries:
        author_match = re.search(r"author\s*=\s*\{(.*?)\}\s*,", body, re.DOTALL)
        if not author_match:
            continue
        authors = author_match.group(1)
        if re.search(r"(?:^|&|\band\b)\s*[A-Z]\.\s*,", authors) or ", ," in authors:
            malformed.append((key, body))
    for key, body in malformed:
        bib = bib.replace(body, "", 1)
        record["dropped"].append(key)
        pattern = re.compile(
            r"\\(?:[a-zA-Z]*cite[a-zA-Z]*)\*?(?:\[[^\]]*\])?\{[^{}]*\b"
            + re.escape(key)
            + r"\b[^{}]*\}"
        )
        tex, count = pattern.subn("", tex)
        record["citations_removed"] += count
    if malformed or repaired_names:
        try:
            with open(bib_path, "w", encoding="utf-8") as fh:
                fh.write(bib)
        except OSError:
            pass
    if repaired_names:
        log(
            "Finalize (c0): repaired "
            + str(len(repaired_names))
            + " BibTeX author name(s) biber would reject (empty comma part)"
        )
    if empty_removed:
        log(
            "Finalize (c0): removed "
            + str(empty_removed)
            + " empty citation command(s) before compile"
        )
    if malformed:
        log(
            "Finalize (c0): removed "
            + str(len(malformed))
            + " bibliography entry(ies) with malformed author metadata and "
            + str(record["citations_removed"])
            + " citation(s) to them"
        )
    return tex, record

def _apply_number_unit_rules(
    tex: str,
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Phase 1i section 4.1 I15/I16: the release text's units come from the keys.

    One deterministic pass over the compiled manuscript, on the same number
    inventory the run writes to numbers.tex: a percentage key prints its own
    unit (and never a proportion), zero prints "none", a small p prints the
    APA floor, and a from/to range whose endpoints render the same prints one
    endpoint.  The record is stored in finalize.json; the function is separate
    so the acceptance tests can replay it on a recorded cell's own paper.tex.
    """
    from src import numbers

    entries = numbers.inventory(results or {}, data_report)
    return numbers.normalize_tex_units(tex, entries)


def finalize_manuscript(
    ctx: Any,
    config: dict,
    log: Optional[LogFn] = None,
) -> dict:
    """Produce the released PDF inside VERIFYING and measure it.

    Called once at the START of VERIFYING, before the invariant battery. See
    the module docstring for the order of operations and why. Returns a
    JSON-ready record that the orchestrator writes into run_status.json under
    "finalize" and writes beside the paper as finalize.json.

    It mutates no context state: the caller stores the returned compile and
    PDF-integrity payloads where the rest of VERIFYING reads them, so a
    caller that checkpoint-resumes cannot be surprised by a half-applied
    finalize.
    """
    log = log or _noop_log
    started = time.time()
    output_dir = str(getattr(ctx, "output_dir", "") or "")
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "ran": False,
        "why": "",
        "error": None,
        "ok": False,
        "output_dir": output_dir,
        "timestamp": _now(),
        "numbers": {},
        "tables": {},
        "references": {},
        "sentence_rewrites": {},
        "prose_decimals": {},
        "checks": {},
        "assembler": {},
        "apa_tables": {},
        "style_pass": {},
        "abstract_fallback": {},
        "primary_analysis": {},
        "consistency_review": {},
        "pdf_figure_checks": {},
        "compile": {},
        "pdf_integrity": {},
        "hashes": {},
        "transforms": {
            "steps": [],
            "broken": False,
            "why": "",
            "initial_sha256": "",
        },
        "fail_closed": {
            "placeholder_text": False,
            "figure_caption_mismatch": False,
            "reference_not_verified": False,
            # Phase 1e section 1 owner-approved facts (one producer each).
            "assistant_text": False,
            "abstract_missing_primary_result": False,
            "count_as_decimal": False,
            "code_identifier_in_prose": False,
            "citation_outside_bibliography": False,
            "figure_metadata_missing": False,
            "figure_not_rendered": False,
            "required_display_missing": False,
            # G7 is recorded but advisory (Lead ruling 2026-11-02).
            "running_head_invalid": False,
            "primary_analysis_failed": False,
            # Phase 1f section 2.2: the manuscript transformation hash chain.
            "transform_not_applied": False,
            # Phase 1f section 1/Q27/Q29 facts. They are observed and recorded
            # now; release.py promotes each to fail-closed only after its
            # production false-positive rate is 0 and its production-path
            # mutation recall is 1.0 (PHASE1F_PENDING_FACTS there).
            "figure_caption_encoding_mismatch": False,
            "figure_label_collision": False,
            "figure_encoding_conflict": False,
            "claim_rule_violation": False,
            "figure_font_too_small": False,
            "figure_raw_code": False,
            "figure_numbering": False,
            "figure_uncited": False,
            "figure_degenerate": False,
            "figure_duplicate": False,
            # Phase 1i section 1 observed/pending facts (recorded, non-blocking).
            "raw_identifier_in_prose": False,
            "number_unit_mismatch": False,
            "key_role_mismatch": False,
            "claim_number_conflict": False,
            "estimator_disagreement": False,
            # Phase 1j WP3 observed fact (recorded, non-blocking).
            "fact_role_mismatch": False,
        },
        "duration_s": 0.0,
    }
    fcfg = _finalize_config(config)
    chain: Optional[_TransformChain] = None

    try:
        if not fcfg.get("enabled", True):
            result["why"] = "finalize disabled by verification.finalize.enabled"
            log("Finalize: skipped (" + result["why"] + ")")
            return result
        if not output_dir or not os.path.isdir(output_dir):
            result["why"] = "output directory missing"
            log("Finalize: skipped (" + result["why"] + ")")
            return result
        present, why = manuscript_present(output_dir)
        if not present:
            result["why"] = "no manuscript: " + why
            log("Finalize: skipped (no manuscript: " + why + ")")
            return result

        result["ran"] = True
        assembly_findings: list[dict] = []
        results, data_report = _load_artifacts(ctx, output_dir)
        # Phase 1e section 2.2: the locked spec declares the primary analysis
        # and its required result keys.  A missing or errored required key is
        # the primary_analysis_failed fact (mapped in release.py).
        result["primary_analysis"] = _collect_primary_analysis(output_dir, results)
        if result["primary_analysis"].get("failed"):
            result["fail_closed"]["primary_analysis_failed"] = True
            log(
                "Finalize (a): primary analysis failed: "
                + str(result["primary_analysis"].get("detail"))
            )
        tex_before = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        # What the Writer's stage produced, kept for traceability. It is not
        # released; it makes "what did finalize change?" answerable.
        _write_once(os.path.join(output_dir, "paper_writer_stage.tex"), tex_before)
        result["hashes"]["paper_tex_before"] = _sha256_text(tex_before)
        chain = _TransformChain(output_dir, result["hashes"]["paper_tex_before"])
        result["transforms"] = chain.state()

        # (a) numbers and tables from the run's own artifacts
        chain.begin()
        result["numbers"] = _regenerate_numbers(
            results, data_report, output_dir, log
        )
        result["tables"] = _regenerate_tables(results, output_dir, log)
        tex_now = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        unwrapped_tex, n_unwrapped = _unwrap_input_table_wrappers(tex_now, log)
        if n_unwrapped:
            with open(
                os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
            ) as fh:
                fh.write(unwrapped_tex)
            result["tables"]["unwrapped_table_floats"] = n_unwrapped
        chain.end(
            "numbers_tables_unwrap",
            reported_changes=n_unwrapped,
            detail={
                "numbers": result["numbers"].get("status")
                if isinstance(result["numbers"], dict)
                else None,
                "tables": result["tables"].get("status")
                if isinstance(result["tables"], dict)
                else None,
            },
        )
        chain.begin()
        naming_skipped: list[dict[str, Any]] = []
        named_tex, n_named = _name_the_best_model(
            _read_text(os.path.join(output_dir, "paper.tex")) or "",
            results,
            log,
            skipped=naming_skipped,
        )
        if n_named:
            with open(
                os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
            ) as fh:
                fh.write(named_tex)
            result["best_model_named_in_prose"] = n_named
        if naming_skipped:
            # Batch 51.1: each phrase the step left as written, with its reason.
            result["best_model_naming_skipped"] = naming_skipped
        chain.end("name_best_model", reported_changes=n_named)
        chain.begin()
        stripped_tex, n_stripped = _strip_missing_figures(
            _read_text(os.path.join(output_dir, "paper.tex")) or "",
            output_dir,
            log,
        )
        if n_stripped:
            with open(
                os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
            ) as fh:
                fh.write(stripped_tex)
            result["figures_removed_missing_file"] = n_stripped
        chain.end("strip_missing_figures", reported_changes=n_stripped)
        # (a1) Phase 1e section 3.4: APA tables from the results, before the
        # assembler places them by display id.
        chain.begin()
        result["apa_tables"] = _run_apa_tables(
            ctx, config, output_dir, results, data_report, log
        )
        chain.end(
            "apa_tables",
            # APA tables are written under tables/, not into paper.tex: zero
            # manuscript edits claimed. The count is evidence, not an edit.
            reported_changes=0,
            detail={
                "tables_written": len((result["apa_tables"] or {}).get("written") or [])
                if isinstance(result["apa_tables"], dict)
                else 0
            },
        )
        # (a2) Phase 1e section 2.5: the deterministic assembler re-assembles
        # the Writer's restricted output against the template, places the
        # displays and computes the running head; the whole-document model
        # repair is gone.  A missing assembler is recorded, never fatal.
        chain.begin()
        result["assembler"] = _run_assembler(ctx, config, output_dir, results, log)
        result["assembly"] = result["assembler"]
        assembly_findings = list(result["assembler"].get("findings") or [])
        # Captions: when the deterministic assembler ran it already wrote the
        # APA caption and Note from the display plan (figure_contract entries).
        # The legacy regenerator would overwrite that with its one-line
        # title+note caption and duplicate the note, so it is only used on the
        # legacy path that did not assemble.
        assembler_ran = bool((result.get("assembler") or {}).get("ran"))
        if assembler_ran:
            caption_tex, n_captions = (
                _read_text(os.path.join(output_dir, "paper.tex")) or "",
                0,
            )
        else:
            caption_tex, n_captions = _regenerate_figure_captions(
                _read_text(os.path.join(output_dir, "paper.tex")) or "",
                output_dir,
                log,
            )
        if n_captions:
            with open(
                os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
            ) as fh:
                fh.write(caption_tex)
            result["figure_captions_regenerated"] = n_captions
            # The caption regenerator can re-introduce a float inside another
            # float's note paragraph (LaTeX then drops it: "Float(s) lost").
            # De-nest deterministically right after it, before any later step
            # reads the source.
            caption_tex = (
                _read_text(os.path.join(output_dir, "paper.tex")) or ""
            )
            caption_tex, n_nested_caption = _unnest_float_environments(caption_tex)
            if n_nested_caption:
                with open(
                    os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
                ) as fh:
                    fh.write(caption_tex)
                result["floats_unnested_after_captions"] = n_nested_caption
                log(
                    "Finalize (a2): moved "
                    + str(n_nested_caption)
                    + " nested float(s) after caption regeneration"
                )

        chain.end(
            "assemble_and_captions",
            # The assembler rewrites paper.tex by construction, so the step
            # claims an edit only when it ran; an idempotent assembly that
            # leaves the bytes identical is not the H2 shape (the assembler
            # reports its own no-op through its findings).
            reported_changes=1 if assembler_ran else 0,
            detail={
                "assembler_ran": assembler_ran,
                "captions_regenerated": n_captions,
            },
        )

        # (b) references inside the pipeline, then the prose-decimal rule
        rewrite_sentences: Optional[Callable[..., str]] = None
        if fcfg.get("rewrite_sentences", True):
            rewrite_sentences = _make_rewrite_sentences(ctx, config, log)
        chain.begin()
        result["references"] = _verify_references(
            output_dir, config, rewrite_sentences, log
        )
        refs = result["references"]
        # PHASE1I section 5.4 (I34): the cited canon counts and the entry
        # completeness of the bibliography this run will release, recorded
        # with the same field names the round's E4 report reads.
        result["references_canon"] = _collect_cited_canon_counts(output_dir)
        result["sentence_rewrites"] = {
            "rewritten": _safe_int(refs.get("rewritten")),
            "deleted": _safe_int(refs.get("deleted")),
            "source": refs.get("source"),
        }
        chain.end(
            "verify_references",
            reported_changes=_safe_int(refs.get("rewritten"))
            + _safe_int(refs.get("deleted")),
        )
        if fcfg.get("prose_decimal_rule", True):
            chain.begin()
            # Phase 1j batch 36: the Writer picks a key or rewords; built on
            # the same switch as the sentence rewriter, lazily (no model call
            # unless a sentence is flagged).
            rewrite_numbers: Optional[Callable[..., dict]] = None
            if fcfg.get("rewrite_sentences", True) and fcfg.get("number_rule_keys", True):
                rewrite_numbers = _make_number_rewriter(ctx, config, log)
            tex, prose = _apply_prose_decimal_rule(
                _read_text(os.path.join(output_dir, "paper.tex")) or "",
                output_dir,
                config,
                rewrite_sentences,
                log,
                rewrite_numbers=rewrite_numbers,
            )
            result["prose_decimals"] = prose
            chain.end(
                "prose_decimal_rule",
                reported_changes=_safe_int((prose or {}).get("rewritten"))
                + _safe_int((prose or {}).get("deleted")),
            )

        # (b2) every citation must resolve to a bibliography entry; a missing
        # key gets the approved rewrite-then-delete rule (never a dangling
        # token, which the release policy blocks as an unresolved citation).
        placeholder_authors = (result.get("references") or {}).get(
            "placeholder_authors"
        ) or []
        placeholder_bad = {
            str(key): (
                "cited reference has no author in its retrieved metadata; the "
                "bibliography would print a placeholder author"
            )
            for key in placeholder_authors
        }
        chain.begin()
        result["citation_keys"] = _citation_key_integrity(
            output_dir, rewrite_sentences, log, extra_bad_keys=placeholder_bad
        )
        chain.end("citation_key_integrity")

        # (b4) Phase 1e section 5.3: citation fidelity (literature track).
        # Advisory signals, recorded; it may rewrite/drop unsupported citations,
        # so it runs before the abstract fallback and the check battery.
        chain.begin()
        result["citation_fidelity"] = _run_citation_fidelity(
            ctx, config, output_dir, results, log
        )
        chain.end("citation_fidelity")

        # (b3) Phase 1e section 2.3 / section 1 decision 1: the abstract's
        # primary-result sentence is never deleted.  If it is gone, insert a
        # deterministic sentence from the run's own keys and log it.
        chain.begin()
        # Phase 1g 7.2 I34: the fallback derives its primary key from the
        # declared primary-result type and never borrows another quantity's
        # interval (src/abstract_fallback.py).
        from src.abstract_fallback import (
            ensure_abstract_primary_result as _phase1g_abstract_fallback,
        )

        tex_abstract, abstract_record = _phase1g_abstract_fallback(
            _read_text(os.path.join(output_dir, "paper.tex")) or "",
            output_dir,
            log,
        )
        result["abstract_fallback"] = abstract_record
        if abstract_record.get("inserted"):
            with open(
                os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
            ) as fh:
                fh.write(tex_abstract)
        # The chain records the bytes AFTER the step's write (the harness
        # replay caught end-before-write as a false transform_not_applied).
        chain.end(
            "abstract_fallback",
            reported_changes=1 if abstract_record.get("inserted") else 0,
        )

        # (b5) deterministic content repairs that keep the release compile and
        # the fail-closed prose facts honest: undefined \val keys (compile
        # errors), package/refuter identifiers in prose (code_identifier fact),
        # and the E-value method citation (citation_outside_bibliography fact).
        chain.begin()
        repair_tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        repairs_input = repair_tex
        repair_tex, unknown_val = _repair_unknown_val_keys(
            repair_tex, output_dir, log
        )
        repair_tex, n_software = _sanitise_software_talk(repair_tex, log)
        repair_tex, runtime_keys = _drop_runtime_count_keys(
            repair_tex, output_dir, log
        )
        # Phase 1f H12: cite the verified E-value method source wherever the
        # paper reports an E-value. The advisory MS_EVALUE_UNCITED rule is the
        # repair target; the fail-closed citation_outside_bibliography fact now
        # fires only on a plain-text author-year citation with no entry.
        from src.bibliography import ensure_evalue_method_citation

        bib_path = os.path.join(output_dir, "references.bib")
        evalue_bib_before = _read_text(bib_path) or ""
        repair_tex, evalue_bib_after, evalue_record = ensure_evalue_method_citation(
            repair_tex, evalue_bib_before
        )
        if evalue_bib_after != evalue_bib_before:
            with open(bib_path, "w", encoding="utf-8") as fh:
                fh.write(evalue_bib_after)
        repair_tex, malformed_refs = _remove_malformed_references(
            repair_tex, output_dir, log
        )
        changed = (
            unknown_val.get("keys")
            or n_software
            or runtime_keys.get("removed")
            or evalue_record.get("inserted")
            or evalue_record.get("added_entry")
            or evalue_record.get("interpretation_inserted")
            or evalue_record.get("dropped_sentences")
            or malformed_refs.get("dropped")
            or unknown_val.get("unclosed_closed")
            or unknown_val.get("restored")
        )
        _repairs_claim = (
            len(unknown_val.get("keys") or [])
            + _safe_int(unknown_val.get("restored"))
            + _safe_int(n_software)
            + len(runtime_keys.get("removed") or [])
            + (1 if evalue_record.get("inserted") else 0)
            + (1 if evalue_record.get("added_entry") else 0)
            + (1 if evalue_record.get("interpretation_inserted") else 0)
            + _safe_int(evalue_record.get("dropped_sentences"))
            + _safe_int(malformed_refs.get("dropped"))
        )
        if changed:
            with open(
                os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
            ) as fh:
                fh.write(repair_tex)
            result["content_repairs"] = {
                "unknown_val_keys": unknown_val,
                "software_names_replaced": n_software,
                "runtime_count_keys": runtime_keys,
                "evalue_citation": evalue_record,
                "malformed_references": malformed_refs,
            }
        # The chain records the bytes AFTER the write (H2-shaped guard).
        chain.end(
            "content_repairs",
            # A repair that leaves the text byte-identical is a no-op whatever
            # its counters say; claim only actual manuscript edits.
            reported_changes=(
                _repairs_claim if repair_tex != repairs_input else 0
            ),
            detail={
                "software_names_replaced": n_software,
                "counter_total": _repairs_claim,
            },
        )

        # (c) Phase 1g section 2.1: the release check battery does NOT run here.
        # The facts are computed once, after the final compile, from the final
        # paper.tex, paper.pdf and paper.log.  An early battery here only
        # produced stale flags and the snapshot the I2 rollback restored.
        tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        # Kept only so the (diagnosed) compile fallback can name what it
        # compares against; it is never a bypass around the final battery.
        tex_pre_consistency = tex

        # (c2) the runtime post-write consistency review (section 2.6): run
        # once over the finished paper, route major/critical findings to
        # targeted rewrites, then re-run the deterministic checks once on the
        # rewritten source and recompile.
        chain.begin()
        consistency_input_sha = _sha256_file(
            os.path.join(output_dir, "paper.tex")
        ) or ""
        consistency: dict[str, Any] = {"ran": False, "why": "not run"}
        try:
            tex, consistency = _post_write_consistency_review(
                ctx,
                config,
                output_dir,
                tex,
                results,
                data_report,
                result["tables"],
                log,
            )
        except Exception as exc:  # noqa: BLE001 - recorded, never fatal
            consistency = {
                "ran": False,
                "why": "",
                "error": type(exc).__name__ + ": " + str(exc),
            }
            log("Finalize (c2): consistency review crashed: " + str(exc))
        result["consistency_review"] = consistency
        consistency_output_sha = _sha256_file(
            os.path.join(output_dir, "paper.tex")
        ) or ""
        chain.end(
            "consistency_review",
            # n_fixed counts findings the review says it fixed, not bytes it
            # actually wrote (the harness replay caught a pass that changed
            # nothing but reported 4 fixes -> transform_not_applied). Claim an
            # edit only when the released source actually changed.
            reported_changes=(
                _safe_int(consistency.get("n_fixed"))
                if consistency_output_sha != consistency_input_sha
                else 0
            ),
            detail={
                "ran": bool(consistency.get("ran")),
                "counter_total": _safe_int(consistency.get("n_fixed")),
                "paper_tex_changed": bool(
                    consistency_output_sha != consistency_input_sha
                ),
            },
            fingerprints=_consistency_fingerprints(consistency),
        )
        if consistency.get("figure_caption_mismatch"):
            # A review finding is a CLAIM, not the observed JSON fact. The
            # fail-closed fact is produced deterministically by the figure
            # contract / PDF checks; promoting an LLM claim to fail-closed
            # blocked a cell whose figure metadata the contract found
            # consistent (Phase 1e smoke). Recorded as an advisory claim.
            result["consistency_review"][
                "figure_caption_mismatch_claim"
            ] = True
        # (c3) Phase 1e section 4.3: the humanizer-based style pass runs AFTER
        # the consistency review and BEFORE the final check battery, so the
        # checks see the text that will be released.  A missing style pass is
        # a recorded no-op; it never aborts finalize.
        chain.begin()
        _pre_style_chain_tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        result["style_pass"] = _run_style_pass(ctx, config, output_dir, log)
        tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        _style_record = result["style_pass"] if isinstance(result["style_pass"], dict) else {}
        _global_edit = _style_record.get("global_edit") or {}
        _tr_edit = _style_record.get("targeted_repair") or {}
        _tr_applied = sum(
            1
            for _s in (_tr_edit.get("sentences") or [])
            if isinstance(_s, dict) and _s.get("accepted")
        )
        _raw_style_changes = (
            _safe_int(_style_record.get("n_rewrites_accepted"))
            + _safe_int((_global_edit or {}).get("n_duplicate_sentences_dropped"))
            + _safe_int((_global_edit or {}).get("n_limitation_mentions_dropped"))
            + _tr_applied
        )
        chain.end(
            "style_pass",
            reported_changes=0 if tex == _pre_style_chain_tex else max(1, _raw_style_changes),
            detail={
                "ran": bool(_style_record.get("ran")),
                "rolled_back": bool(_style_record.get("rolled_back")),
            },
            fingerprints=_style_fingerprints(
                _style_record,
                tex,
            ),
        )
        # (c4) Phase 1f section 5.6 (H9): write registry identifiers out in
        # reader prose on the text the release checks and the PDF will see.
        # Idempotent; the approved Measures-parenthetical and variables-table
        # exceptions are kept by the module.
        chain.begin()
        name_label_before = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        name_label_tex = name_label_before
        try:
            from src.name_labels import replace_identifiers_in_prose

            name_label_tex, name_label_record = replace_identifiers_in_prose(
                name_label_tex,
                results=results,
                dataset=str(getattr(ctx, "dataset_name", "") or ""),
            )
            from src.name_labels import replace_runtime_terms_in_prose

            name_label_tex, runtime_record = replace_runtime_terms_in_prose(
                name_label_tex
            )
            name_label_record["runtime_terms"] = runtime_record
            name_label_record["n_replaced"] = _safe_int(
                name_label_record.get("n_replaced")
            ) + _safe_int(runtime_record.get("n_replaced"))
            from src.name_labels import (
                identifier_labels as _identifier_labels,
                replace_machine_tokens_in_prose,
            )

            # Phase 1h section 3 (J28): the repair replaces an identifier with
            # its registry label or removes it, never respelling it and never
            # touching math mode. The label map is the run's own registry +
            # result-key labels, passed in rather than re-derived inside.
            try:
                _labels = _identifier_labels(
                    results, str(getattr(ctx, "dataset_name", "") or "") or None
                )
            except Exception:  # noqa: BLE001 - labels are a repair input, not a gate
                _labels = {}

            # Phase 1g I27: a display id or variable code must become real
            # words (the registered display title when the locked spec names
            # one), never a respelled machine token.
            display_titles: dict[str, str] = {}
            try:
                _label_spec = _spec_for_checks(output_dir, ctx)
                for _display in _label_spec.get("required_displays") or []:
                    if not isinstance(_display, dict):
                        continue
                    _display_id = str(_display.get("id") or "")
                    _display_title = str(_display.get("title") or "")
                    if _display_id and _display_title:
                        display_titles[_display_id] = _display_title
                        display_titles[_display_id.replace("_", " ")] = _display_title
            except Exception:  # noqa: BLE001 - the label pass never loses the paper
                display_titles = {}
            name_label_tex, machine_record = replace_machine_tokens_in_prose(
                name_label_tex,
                display_titles=display_titles,
                labels=_labels,
            )
            name_label_record["machine_tokens"] = machine_record
            name_label_record["n_replaced"] = _safe_int(
                name_label_record.get("n_replaced")
            ) + _safe_int(machine_record.get("n_replaced"))
        except Exception as exc:  # noqa: BLE001 - a label failure never loses the paper
            name_label_record = {"ran": False, "error": str(exc)}
        if name_label_tex and name_label_tex != name_label_before:
            with open(
                os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
            ) as fh:
                fh.write(name_label_tex)
            log(
                "Finalize (c4): replaced "
                + str((name_label_record or {}).get("n_replaced"))
                + " prose identifier(s) with registry labels"
            )
        result["identifier_labels"] = name_label_record
        chain.end(
            "name_labels",
            reported_changes=(
                _safe_int((name_label_record or {}).get("n_replaced"))
                if name_label_tex != name_label_before
                else 0
            ),
            detail={"ran": bool((name_label_record or {}).get("ran"))},
            fingerprints=_name_label_fingerprints(name_label_record),
            removal_reason=(
                "the registry-label pass replaced a machine token inside an "
                "earlier accepted rewrite"
            ),
        )

        # (c5) Phase 1g section 5: deterministic reader-prose repairs that must
        # land BEFORE the compile so the PDF and the final battery see them.
        # A check flags only what survives these targeted repairs.
        chain.begin()
        prose_before = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        prose_after = prose_before
        prose_repair_record: dict = {}
        try:
            from src.assembler import disambiguate_duplicate_headings_in_tex
            from src.prose_checks import (
                repair_empty_ranges,
                repair_pipeline_vocabulary,
                repair_reader_prose_artifacts,
            )

            prose_after, vocabulary_record = repair_pipeline_vocabulary(prose_after)
            # Phase 1j WP2: no subject is pasted in front of an orphaned verb
            # any more. The citation steps no longer orphan a verb (a citation
            # leaves with its whole sentence), and a sentence that still opens
            # lower-case is the blocking citation_subject_missing fact: the
            # sentence goes back to the Writer, not to a template subject.
            subject_record = {
                "ran": False,
                "reason": "retired in Phase 1j WP2 (whole-sentence citation rule; citation_subject_missing blocks)",
            }
            # Phase 1h section 4.3 (J13): no empty ranges -- "between X and Y"
            # whose rendered endpoints are equal prints one value. Reads
            # numbers.tex, only equal endpoints, records every rewrite.
            prose_after, empty_range_record = repair_empty_ranges(
                prose_after, output_dir
            )
            prose_after, reader_artifacts_record = repair_reader_prose_artifacts(
                prose_after, output_dir, results=results
            )
            prose_after, dup_headings_record = disambiguate_duplicate_headings_in_tex(
                prose_after
            )
            prose_repair_record = {
                "pipeline_vocabulary": vocabulary_record,
                "citation_subject": subject_record,
                "empty_ranges": empty_range_record,
                "reader_artifacts": reader_artifacts_record,
                "duplicate_headings": dup_headings_record,
            }
        except Exception as exc:  # noqa: BLE001 - a repair never loses the paper
            prose_repair_record = {"ran": False, "error": type(exc).__name__ + ": " + str(exc)}
        if prose_after != prose_before:
            with open(
                os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
            ) as fh:
                fh.write(prose_after)
            result["reader_prose_repairs"] = prose_repair_record
            log("Finalize (c5): repaired reader prose (pipeline vocabulary / citation subjects)")
        chain.end(
            "reader_prose_repairs",
            reported_changes=1 if prose_after != prose_before else 0,
            detail={"ran": bool(prose_repair_record)},
            removal_reason=(
                "a reader-prose repair rewrote a clause inside an earlier rewrite"
            ),
        )

        # The label pass rewrote paper.tex.  The release battery runs after the
        # compile below, on exactly the text the PDF renders (Phase 1g 2.1).
        tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""

        # (c6) Phase 1i section 4.1 I15/I16: units from the key.  Percentages
        # keep the unit and are never printed as proportions, zero prints
        # "none", a p below .001 prints the APA floor, and a from/to range
        # whose endpoints render the same prints one endpoint.  The same
        # number inventory the run writes to numbers.tex decides.
        chain.begin()
        number_unit_before = tex
        try:
            number_unit_tex, number_unit_record = _apply_number_unit_rules(
                tex, results, data_report
            )
            if number_unit_tex != tex:
                with open(
                    os.path.join(output_dir, "paper.tex"), "w", encoding="utf-8"
                ) as fh:
                    fh.write(number_unit_tex)
                tex = number_unit_tex
                log(
                    "Finalize (c6): number units: "
                    + str(number_unit_record.get("percent_unit_removed"))
                    + " percent unit(s), "
                    + str(number_unit_record.get("p_value_sign"))
                    + " p-value sign(s), "
                    + str(number_unit_record.get("empty_ranges"))
                    + " empty range(s)"
                )
            result["number_units"] = number_unit_record
        except Exception as exc:  # noqa: BLE001 - a unit repair never loses the paper
            result["number_units"] = {
                "ran": False,
                "error": type(exc).__name__ + ": " + str(exc),
            }
        chain.end(
            "number_units",
            reported_changes=1 if tex != number_unit_before else 0,
            removal_reason=(
                "the section 4.1 number-unit rule rewrote a clause inside an "
                "earlier rewrite"
            ),
        )

        # (d) the release compile and (e) the PDF-text check on it
        pdf_figure_findings: list[dict] = []
        pdf_figure_unavailable = None
        pdf_figure_error = None
        if fcfg.get("compile", True):
            result["stale_bib_state_cleared"] = _clear_stale_bibliography_state(
                output_dir, log
            )
            # Phase 1f: the release compile's repair loop legitimately rewrites
            # paper.tex to fix LaTeX errors, so the compile is a manuscript
            # transformation and must be INSIDE the hash chain. Without this,
            # any run whose release compile needed a repair ended with
            # transform_not_applied (the replay bench caught it on 8e2d50f).
            chain.begin()
            result["compile"] = _compile_release(output_dir, config, log)
            chain.end(
                "release_compile_repair",
                # The step's contract is paper.tex edits it CLAIMS; the compile
                # step claims none (a clean compile leaves the text unchanged,
                # and the repair's rewrite is recorded in detail).
                reported_changes=0,
                detail={
                    "errors_before": (result.get("compile") or {}).get("errors_before"),
                    "errors_after": (result.get("compile") or {}).get("errors_after"),
                    "paper_tex_sha256_after": _sha256_text(
                        _read_text(os.path.join(output_dir, "paper.tex")) or ""
                    ),
                },
                removal_reason=(
                    "the release compile's LaTeX escape repair rewrote the span"
                ),
            )
            # Phase 1g 2.2: a failed compile is DIAGNOSED, not blindly
            # restored.  The chain's recorded outputs find the step and the
            # paragraph that introduced the error; only that edit is removed.
            # If anything is discarded the transform chain names each
            # fingerprint and transform_not_applied is set -- the run blocks,
            # but the PDF exists and the record says why.
            compiled = result["compile"] or {}
            if not compiled.get("clean"):
                chain.begin()
                fallback, recovered = _diagnose_compile_failure(
                    output_dir, chain, consistency, log
                )
                consistency["rollback"] = fallback
                if fallback.get("applied") and recovered:
                    # Phase 1h section 3 (J21): the release decision reads the
                    # LAST compile. The pre-fallback repair record must be
                    # replaced, or a successfully recovered paper still blocks
                    # on errors that no longer exist.
                    compiled = _apply_compile_fallback_record(
                        compiled, fallback, recovered
                    )
                    result["compile"] = compiled
                    result["hashes"]["paper_tex_after"] = _sha256_text(
                        _read_text(os.path.join(output_dir, "paper.tex")) or ""
                    )
                elif fallback.get("attempted"):
                    compiled = dict(compiled)
                    compiled["fallback"] = fallback
                    result["compile"] = compiled
                chain.end(
                    "compile_fallback",
                    reported_changes=1 if fallback.get("actions") else 0,
                    detail={
                        "blamed_step": fallback.get("blamed_step"),
                        "errors_before": fallback.get("errors_before"),
                        "errors_after": fallback.get("errors_after"),
                        "actions": fallback.get("actions"),
                        "reason": fallback.get("reason"),
                    },
                    removal_reason=(
                        "the diagnosed compile fallback removed the edit that "
                        "introduced the LaTeX error"
                    ),
                    break_reason=(
                        "the compile fallback removed a diagnostic edit and "
                        "could not re-apply it (the discarded fingerprints are "
                        "named in this step)"
                        if fallback.get("applied")
                        else ""
                    ),
                )
                if not fallback.get("applied"):
                    log(
                        "Finalize (d): compile fallback could not produce a "
                        "clean compile: " + str(fallback.get("reason") or "")
                    )
            else:
                consistency["rollback"] = {"attempted": False, "applied": False}
            # The fix trial (2026-11-10): a table float that LaTeX reports as
            # too large for the page is set one planned size smaller, from
            # LaTeX's own measurement in paper.log (src.table_height_repair).
            # The recompile just below then renders the changed float, and the
            # release battery's table_overflow reads that render: it still
            # blocks a float that is still too large.
            if result.get("compile"):
                result["table_height_replan"] = _replan_tall_tables(
                    output_dir, chain, log
                )
            # Round 3 (coordinated with evidence): the release decision must
            # describe ONE consistent set of bytes. If a post-compile step (the
            # compiled repair's LaTeX fallback, the reader-prose or number-unit
            # rewrite) changed paper.tex or references.bib after the compile,
            # the recorded paper.log belongs to a different source than the
            # released artifacts. Recompile once on the current sources and keep
            # the second record (the superseded one is retained for diagnosis).
            if result.get("compile") and _sources_changed_since_compile(
                result["compile"], output_dir
            ):
                superseded = dict(result["compile"] or {})
                chain.begin()
                result["compile"] = _compile_release(output_dir, config, log)
                result["compile"]["recompiled_after_source_change"] = True
                sup_repair = superseded.get("repair") if isinstance(superseded.get("repair"), dict) else {}
                cur_repair = result["compile"].get("repair") if isinstance(result["compile"].get("repair"), dict) else None
                if isinstance(cur_repair, dict) and sup_repair:
                    for del_field in ("deleted_refs", "deleted_echoes"):
                        prior_items = [
                            dict(x) for x in (sup_repair.get(del_field) or []) if isinstance(x, dict)
                        ]
                        if prior_items:
                            cur_items = [
                                dict(x) for x in (cur_repair.get(del_field) or []) if isinstance(x, dict)
                            ]
                            cur_repair[del_field] = prior_items + cur_items
                result["compile"]["superseded_compile"] = {
                    key: superseded.get(key)
                    for key in (
                        "input_hashes",
                        "source_hashes_after_compile",
                        "sources_changed_during_compile",
                        "errors_after",
                        "clean",
                        "repair",
                    )
                }
                chain.end(
                    "post_compile_source_recompile",
                    reported_changes=0,
                    detail={
                        "why": (
                            "paper.tex/references.bib changed after the release "
                            "compile; the release record must describe the bytes "
                            "the PDF was actually rendered from"
                        ),
                        "superseded_compile": result["compile"]["superseded_compile"],
                        "errors_after": result["compile"].get("errors_after"),
                        "clean": result["compile"].get("clean"),
                    },
                )
                result["hashes"]["paper_tex_after"] = _sha256_text(
                    _read_text(os.path.join(output_dir, "paper.tex")) or ""
                )
                log(
                    "Finalize (d2): sources changed after the release compile; "
                    "recompiled once on the current paper.tex/references.bib"
                )
            # (d3) V7 Post-Compile PDF Falsifier + Bounded Surgical Repair Loop:
            # Opt-in (v7.pdf_falsifier_repair.enabled). Audits the compiled PDF
            # against run records, surgically repairs error-level prose/note spans
            # through locked rewrite_contract validation, and recompiles with
            # automatic rollback on any LaTeX compile error. Runs BEFORE the final
            # release battery so every deterministic gate sees the final bytes.
            _v7_pfr_cfg = ((config or {}).get("v7") or {}).get("pdf_falsifier_repair")
            if (
                isinstance(_v7_pfr_cfg, dict)
                and _v7_pfr_cfg.get("enabled")
                and (result.get("compile") or {}).get("clean")
            ):
                chain.begin()
                _pfr_before_tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
                try:
                    from src.pdf_falsifier_repair import run_pdf_falsifier_repair_loop

                    _pfr_report = run_pdf_falsifier_repair_loop(
                        output_dir,
                        config,
                        compile_fn=lambda: _compile_release(output_dir, config, log),
                        log=log,
                        ctx=ctx,
                    )
                except Exception as exc:  # noqa: BLE001 - repair never aborts finalize
                    _pfr_report = {"ran": False, "error": type(exc).__name__ + ": " + str(exc)}
                    log("Finalize (d3): PDF falsifier repair raised: " + str(exc))
                result["pdf_falsifier_repair"] = _pfr_report
                _pfr_after_tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
                if isinstance(_pfr_report.get("last_compile"), dict):
                    result["compile"] = dict(_pfr_report["last_compile"])
                if _pfr_after_tex != _pfr_before_tex:
                    result["hashes"]["paper_tex_after"] = _sha256_text(_pfr_after_tex)
                    tex = _pfr_after_tex
                chain.end(
                    "post_compile_pdf_falsifier",
                    reported_changes=(
                        _safe_int(_pfr_report.get("total_repairs_applied"))
                        if _pfr_after_tex != _pfr_before_tex
                        else 0
                    ),
                    detail={
                        "ran": bool(_pfr_report.get("ran")),
                        "passes_executed": _pfr_report.get("passes_executed"),
                        "stopped_reason": _pfr_report.get("stopped_reason"),
                        "initial_errors": _pfr_report.get("initial_errors"),
                        "final_errors_observed": _pfr_report.get("final_errors_observed"),
                        "total_repairs_applied": _pfr_report.get("total_repairs_applied"),
                    },
                    removal_reason=(
                        "the post-compile PDF falsifier repaired a factual contradiction "
                        "inside an earlier rewrite"
                    ),
                )
            result["pdf_integrity"] = _pdf_integrity(output_dir, log)
            # (e2) Phase 1e section 3.5: PDF-level display facts on the release
            # render (figure_not_rendered, required_display_missing).  The
            # displays track's figure_checks is preferred; pdf_integrity's
            # fallback runs when it has not landed.  A check that cannot run is
            # an unknown, recorded under check_battery_error.
            figure_findings, figure_unavailable, figure_error = (
                _collect_figure_pdf_checks(
                    output_dir,
                    _spec_for_checks(output_dir, ctx),
                    # Phase 1g 3.5: a display that is truly absent blocks
                    # whatever the sentence says and whatever the assembler's
                    # plan claims (a recorded sidecar with no PDF behind it was
                    # counted as present in Phase 1f).  The released PDF is the
                    # authority, so required displays are always checked here.
                    include_required_displays=True,
                )
            )
            result["pdf_figure_checks"] = {
                "n_findings": len(figure_findings),
                "by_code": {},
                "unavailable": figure_unavailable,
                "error": figure_error,
            }
            for finding in figure_findings:
                code = str(finding.get("code") or "unspecified")
                result["pdf_figure_checks"]["by_code"][code] = (
                    result["pdf_figure_checks"]["by_code"].get(code, 0) + 1
                )
            pdf_figure_findings = list(figure_findings)
            pdf_figure_unavailable = figure_unavailable
            pdf_figure_error = figure_error
        else:
            result["why"] = "compile disabled by verification.finalize.compile"
        # Phase 1h section 3 (J1/J19): the single required-display producer, on
        # the released paper.tex/paper.pdf. run_status, the gate and the release
        # decision read this list; no other module counts this fact.
        try:
            from src.figure_checks import required_display_status

            result["display_status"] = required_display_status(
                output_dir, _spec_for_checks(output_dir, ctx)
            )
        except Exception as exc:  # noqa: BLE001 - an unavailable count is an unknown
            result["display_status"] = {
                "error": type(exc).__name__ + ": " + str(exc),
                "missing": [],
            }
            result["check_battery_error"] = (
                "required-display producer failed: " + type(exc).__name__
            )
        # ------------------------------------------------------------------
        # FINAL RELEASE BATTERY (Phase 1g 2.1): ONE computation, on the files
        # the reader gets.  Every check below reads the final paper.tex and the
        # final paper.pdf/paper.log; no earlier check result is carried over
        # and no step may restore one.
        # ------------------------------------------------------------------
        tex = _read_text(os.path.join(output_dir, "paper.tex")) or ""
        checks, flags, unavailable, check_errors = _run_checks(
            output_dir, config, tex, results, data_report, log
        )
        result["checks"] = checks
        result["check_battery"] = {
            "ran": True,
            "source": "final_release_files",
            "paper_tex_sha256": _sha256_text(tex),
        }
        _merge_final_check_flags(result["fail_closed"], flags)
        check_problems: list[str] = []
        check_problems_extra: list[str] = []
        # PDF-level figure findings run on the released PDF and join the same
        # battery (they are not a trailing step after the facts anymore).
        if pdf_figure_findings:
            _merge_checks_findings(result["checks"], pdf_figure_findings, "figure_checks")
            if any(
                item.get("code") == "figure_metadata_missing"
                for item in pdf_figure_findings
            ):
                result["checks"]["findings"] = [
                    item
                    for item in (result["checks"].get("findings") or [])
                    if not (
                        item.get("code") == "figure_metadata_missing"
                        and item.get("source") == "manuscript_checks"
                    )
                ]
                _recount_checks(result["checks"])
        if pdf_figure_unavailable and not pdf_figure_findings:
            if not str(pdf_figure_unavailable).startswith("paper.pdf"):
                check_problems_extra.append(
                    "PDF-level figure checks unavailable: "
                    + str(pdf_figure_unavailable)
                )
        if pdf_figure_error:
            check_problems_extra.append(
                "PDF-level figure checks raised: " + str(pdf_figure_error)
            )
        # Phase 1g page checks: tables, figures and reader text, computed from
        # the final paper.tex/paper.pdf/paper.log by the producer modules named
        # in verification.finalize.page_checks.  An absent or raising producer
        # is an unknown, not a pass.
        page_findings, page_unavailable, page_errors = _collect_page_checks(
            output_dir, config, tex, results
        )
        for missing_producer in page_unavailable:
            check_problems_extra.append(
                "required page-check producer unavailable: " + str(missing_producer)
            )
        for page_error in page_errors:
            check_problems_extra.append(
                "page-check producer raised: " + str(page_error)
            )
        if page_findings:
            _merge_checks_findings(result["checks"], page_findings, "page_checks")
            _flag_findings(page_findings, result["fail_closed"])
        _flag_findings(result["checks"].get("findings") or [], result["fail_closed"])
        fidelity = result.get("citation_fidelity")
        fidelity_signals = _citation_fidelity_signals(fidelity)
        if fidelity_signals:
            # Phase 1j Part 3: the reader's blocking signals set the fail_closed
            # flags release.decide_release reads; advisory signals stay findings.
            fidelity_findings, fidelity_flags = _citation_fidelity_checks(
                fidelity_signals
            )
            existing = {
                (item.get("code"), item.get("message"))
                for item in (checks.get("findings") or [])
                if isinstance(item, dict)
            }
            added_fid = [
                item
                for item in fidelity_findings
                if (item.get("code"), item.get("message")) not in existing
            ]
            if added_fid:
                checks.setdefault("findings", []).extend(added_fid)
                checks["n_findings"] = len(checks.get("findings") or [])
                by_code = checks.get("by_code") or {}
                for item in added_fid:
                    code = str(item.get("code") or "unspecified")
                    by_code[code] = by_code.get(code, 0) + 1
                checks["by_code"] = by_code
                checks.setdefault("by_source", {})
                checks["by_source"]["citation_fidelity"] = len(added_fid)
            if fidelity_flags:
                result.setdefault("fail_closed", {}).update(fidelity_flags)
        if assembly_findings:
            existing = {
                (item.get("code"), item.get("message"))
                for item in checks.get("findings") or []
                if isinstance(item, dict)
            }
            added = [
                item
                for item in assembly_findings
                if (item.get("code"), item.get("message")) not in existing
            ]
            if added:
                checks.setdefault("findings", []).extend(added)
                checks["n_findings"] = len(checks.get("findings") or [])
                by_code = checks.get("by_code") or {}
                for item in added:
                    code = str(item.get("code") or "unspecified")
                    by_code[code] = by_code.get(code, 0) + 1
                checks["by_code"] = by_code
                checks.setdefault("by_source", {})
                checks["by_source"]["assembler"] = len(added)
                _flag_findings(checks["findings"], result["fail_closed"])

        if unavailable:
            check_problems.append(
                "required check module(s) unavailable: " + ", ".join(unavailable)
            )
        if check_errors:
            check_problems.append("check(s) raised: " + "; ".join(check_errors))
        # A check battery that did not complete is an unknown, not a clean
        # result. It is reported under the same release signal as the
        # invariant battery (battery_error), not as a finalize crash.
        if check_problems or check_problems_extra:
            result["check_battery_error"] = " | ".join(
                check_problems + check_problems_extra
            )
        if refs.get("ran") is False:
            result["error"] = (
                "reference verification did not run: "
                + str(refs.get("error") or refs.get("why") or "unknown")
            )
        if refs.get("ran"):
            # Fail closed on the observed facts themselves, not only on the
            # hook's own flag: any not_found left after the rewrite rule, or
            # fewer than the configured share verified, is a signal.
            not_found_left = _safe_int(refs.get("not_found"))
            total_refs = _safe_int(refs.get("n"))
            share = refs.get("verified_share")
            min_share = float(
                _finalize_config(config).get(
                    "min_verified_share", DEFAULT_MIN_VERIFIED_SHARE
                )
            )
            result["fail_closed"]["reference_not_verified"] = bool(
                refs.get("fail_closed")
                or not_found_left
                or (
                    total_refs > 0
                    and isinstance(share, (int, float))
                    and float(share) < min_share
                )
            )
        else:
            result["fail_closed"]["reference_not_verified"] = True

        result["hashes"]["paper_tex_after"] = _sha256_text(
            _read_text(os.path.join(output_dir, "paper.tex")) or ""
        )
        transforms_record: Optional[dict] = None
        if chain is not None:
            transforms_record = chain.finalise()
            result["transforms"] = transforms_record
            result["fail_closed"]["transform_not_applied"] = bool(chain.broken)
        # Phase 1g 2.1 / Phase 1h section 3 (J20/J21): recompute every
        # fail-closed fact from the files this run is about to store.  A
        # disagreement between the stored facts and the released files is
        # fact_recompute_mismatch, its own blocking-from-the-start fact, not a
        # battery error: the paper's facts do not reproduce from its files.
        if _finalize_config(config).get("released_fact_check", True):
            try:
                from src.released_facts import compare_facts

                released_check = compare_facts(
                    output_dir,
                    result["fail_closed"],
                    config,
                    _spec_for_checks(output_dir, ctx),
                    transforms_record,
                )
                result["released_fact_check"] = released_check
                if released_check["mismatches"]:
                    result["fact_recompute_mismatch"] = True
                    result["fail_closed"]["fact_recompute_mismatch"] = True
            except Exception as exc:  # noqa: BLE001 - an unknown is never clean
                result["released_fact_check"] = {
                    "error": type(exc).__name__ + ": " + str(exc)
                }
                result["fact_recompute_mismatch"] = True
                result["fail_closed"]["fact_recompute_mismatch"] = True
        # Phase 1i round-1 fix: closing truthfulness check on the RELEASED
        # files. The released Paper must never cite a key references.bib does
        # not define (that renders as "?"); citation_outside_bibliography is an
        # approved blocking fact, so the run cannot be released.
        _apply_released_citation_fact(result, output_dir, log)
        result["ok"] = (
            result["error"] is None
            and result.get("check_battery_error") is None
            # G7 running head is recorded but advisory (Lead ruling): it must
            # not make finalize non-ok on its own.  Every approved fact blocks.
            and not any(
                value
                for key, value in result["fail_closed"].items()
                if key != "running_head_invalid"
                and key not in OBSERVED_ONLY_FACT_CODES
            )
            and bool((result.get("compile") or {}).get("clean"))
        )
    except Exception as exc:  # noqa: BLE001 - the caller decides what it means
        result["error"] = type(exc).__name__ + ": " + str(exc)
        log("Finalize: FAILED: " + result["error"])
    finally:
        result["duration_s"] = round(time.time() - started, 2)
        if chain is not None:
            try:
                result["transforms"] = chain.finalise()
                if chain.broken:
                    result["fail_closed"]["transform_not_applied"] = True
            except Exception:  # noqa: BLE001 - a chain record never hides the result
                pass
        if output_dir and os.path.isdir(output_dir):
            try:
                _write_json(
                    os.path.join(output_dir, "finalize.json"), result
                )
            except OSError as exc:  # noqa: BLE001 - a failed manifest write is logged
                log("Finalize: could not write finalize.json: " + str(exc))
    return result
