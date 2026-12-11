"""The release decision: may this run be called finished?

Before this module existed the decision was one expression in
``Orchestrator._run_verifying`` -- ``released = not blockers`` -- where
``blockers`` came only from invariant findings whose code was listed in
``verification.blocking_codes`` (one code, ``INV_LATEX_NO_PDF``). Every other
thing the run had learned about its own output was written into
``run_status.json`` as prose and then ignored:

* a crashed invariant battery produced ``released: true, reason: "clean"``,
  because the exception left ``findings == []`` and nothing recorded that
  the verification had not run at all;
* a failed review gate, a Critic verdict of REVISE and a non-empty
  ``ctx.errors`` each produced ``released: true``, and the run ended
  ``COMPLETED`` with exit code 0.

The house rule is that a *check* becomes blocking only after somebody has
measured its false-positive rate. That rule is about checks that fire on
content. It does not apply to "the detector did not run": an unrun check is
not a false positive, it is an unknown, and an unknown must not be reported
as clean. So ``battery_error`` is fail-closed by default and every content
signal is report-only until the operator promotes it -- a one-key change in
``config.yaml`` under ``verification.release_policy.fail_closed_on``.

The function here is pure: no file I/O, no model, no clock. The caller
passes in what it observed and gets back a status it can write down.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

#: Every signal that can be wrong with a finished run. A signal is a fact
#: about the run, not a check that fires on content.
SIGNAL_PRIMARY_ANALYSIS_FAILED = "primary_analysis_failed"
SIGNAL_ENVIRONMENT_MISSING = "environment_missing"
SIGNAL_LATEX_ERRORS_AFTER_REPAIR = "latex_errors_after_repair"
SIGNAL_RAW_KEY_IN_PDF = "raw_key_in_pdf"
SIGNAL_UNRESOLVED_REFERENCE = "unresolved_reference"
SIGNAL_UNKNOWN_VALUE_IN_PRIMARY_CLAIM = "unknown_value_in_primary_claim"
SIGNAL_CRITICAL_FINDINGS = "critical_findings"
#: Phase 1d §1 approved observations. These are facts about the finished
#: manuscript, not detector opinions: a placeholder string a reader can see,
#: a figure whose recorded metadata names a different quantity than its
#: caption, and a reference that verification could not find. They are
#: fail-closed by default in the shipped config.yaml.
SIGNAL_PLACEHOLDER_TEXT = "placeholder_text"
SIGNAL_FIGURE_CAPTION_MISMATCH = "figure_caption_mismatch"
SIGNAL_REFERENCE_NOT_VERIFIED = "reference_not_verified"
#: Phase 1e §1 owner-approved fail-closed facts (2026-11-02). Each is an
#: OBSERVED fact about the finished manuscript or the run's own analysis, not a
#: detector opinion: a reader can see the placeholder / assistant text / a
#: count printed as a decimal / a code identifier / a dangling plain-text
#: citation / a figure whose caption or image is not rendered / a sidecar that
#: records nothing / a required display that is absent. The owner approved
#: each as fail-closed, so they block independent of
#: verification.release_policy.fail_closed_on; the config entry exists for
#: visibility, not for promotion. This is what "approved fact" means: the
#: false-positive-rate rule does not apply, because a fact is not an opinion.
SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT = "abstract_missing_primary_result"
SIGNAL_ASSISTANT_TEXT = "assistant_text"
SIGNAL_COUNT_AS_DECIMAL = "count_as_decimal"
SIGNAL_CODE_IDENTIFIER_IN_PROSE = "code_identifier_in_prose"
SIGNAL_CITATION_OUTSIDE_BIBLIOGRAPHY = "citation_outside_bibliography"
SIGNAL_FIGURE_NOT_RENDERED = "figure_not_rendered"
SIGNAL_FIGURE_METADATA_MISSING = "figure_metadata_missing"
SIGNAL_REQUIRED_DISPLAY_MISSING = "required_display_missing"

#: Phase 1f section 1 owner-approved facts (2026-11-03). transform_not_applied
#: is approved fail-closed now: it is the observation that a manuscript
#: transformation's recorded output is not the input of the next step, or that
#: a step reported changes and wrote bytes identical to its input (H2/H3 would
#: both have tripped it). The other three are approved "under the Q27/Q29
#: conditions": each becomes fail-closed only after its production
#: false-positive rate is 0 and its production-path mutation recall is 1.0.
#: Until those measurements are recorded they are signalled but not blocking.
SIGNAL_TRANSFORM_NOT_APPLIED = "transform_not_applied"
SIGNAL_FIGURE_CAPTION_ENCODING_MISMATCH = "figure_caption_encoding_mismatch"
SIGNAL_FIGURE_LABEL_COLLISION = "figure_label_collision"
SIGNAL_CLAIM_RULE_VIOLATION = "claim_rule_violation"

#: Q27 figure findings promoted to facts under the same condition (production
#: false positives 0 and production-path mutation recall 1.0).  Recorded here
#: so the release decision can name them; promotion is a tuple edit.
SIGNAL_FIGURE_FONT_TOO_SMALL = "figure_font_too_small"
SIGNAL_FIGURE_RAW_CODE = "figure_raw_code"
SIGNAL_FIGURE_NUMBERING = "figure_numbering"
SIGNAL_FIGURE_UNCITED = "figure_uncited"
SIGNAL_FIGURE_DEGENERATE = "figure_degenerate"
SIGNAL_FIGURE_DUPLICATE = "figure_duplicate"

#: G7 (a cut running head) is not in the owner's §1 fact list, but §2.1
#: requires a cut running head mutation to be seen by the release gate and
#: §2.6 says the running head is at most 50 characters of whole words with no
#: ellipsis. It is a reader-visible observation like the others; the derived
#: fact is recorded in docs/OPEN_QUESTIONS.md when the phase report is written.
SIGNAL_RUNNING_HEAD_INVALID = "running_head_invalid"

#: Phase 1g section 1 owner-approved observed facts (2026-11-04).  Each is an
#: observed fact about the page the reader gets.  Under the section-1 rule they
#: are OBSERVED AND REPORTED until they have 0 false positives among their
#: labelled production hits and production-path mutation recall 1.0 with 0
#: probe blocks; from then on they block (one tuple edit below).  The
#: exception is spec_variable_substituted: the owner approved it as blocking
#: from the start because a paper built on a substituted variable answers a
#: question nobody asked.
SIGNAL_TABLE_OVERFLOW = "table_overflow"
SIGNAL_TABLE_TEXT_MISMATCH = "table_text_mismatch"
SIGNAL_IMPOSSIBLE_VALUE = "impossible_value"
SIGNAL_IDENTIFIER_IN_DISPLAY = "identifier_in_display"
SIGNAL_DISPLAY_CLAIM_FALSE = "display_claim_false"
SIGNAL_FIGURE_AUDIT_INCOMPLETE = "figure_audit_incomplete"
SIGNAL_THRESHOLD_MISMATCH = "threshold_mismatch"
SIGNAL_NUMBER_SPACING = "number_spacing"
SIGNAL_SOFTWARE_VERSION_MISMATCH = "software_version_mismatch"
SIGNAL_PIPELINE_VOCABULARY = "pipeline_vocabulary"
SIGNAL_SPEC_VARIABLE_SUBSTITUTED = "spec_variable_substituted"
SIGNAL_CITATION_SUBJECT_MISSING = "citation_subject_missing"
#: Phase 1j Part 3 (owner-approved 2026-11-07): citation fidelity at release.
#: The check did not run (judge unavailable) or more than 10% of the paper's
#: judged citation calls were unjudged; or a citation marked for dropping whose
#: drop could not be applied. A parsed unsupported label stays advisory
#: (citation_unsupported_remaining is not here): its false-positive rate is
#: not measured yet.
SIGNAL_CITATION_FIDELITY_UNAVAILABLE = "citation_fidelity_judge_unavailable"
SIGNAL_CITATION_FIDELITY_UNJUDGED_EXCESSIVE = "citation_fidelity_unjudged_excessive"
SIGNAL_CITATION_DROP_NOT_APPLIED = "citation_drop_not_applied"
#: Phase 1h section 1: three new OBSERVED facts. They are recorded, counted and
#: reported; they become fail-closed only after 0 labelled false positives and
#: production-path mutation recall 1.0 with 0 probe blocks.
SIGNAL_DISPLAY_NOTE_FALSE = "display_note_false"
SIGNAL_DISPLAY_NUMBER_CONFLICT = "display_number_conflict"
SIGNAL_FIGURE_DATA_CLIPPED = "figure_data_clipped"
#: Phase 1h section 3: a finalize check battery that did not complete ("the
#: detector did not run") and the release-time recompute disagreeing with the
#: stored facts ("the paper's facts disagree with themselves") are both
#: observed unknowns, and an unknown is never clean (J20).
SIGNAL_CHECK_BATTERY_ERROR = "check_battery_error"
SIGNAL_FACT_RECOMPUTE_MISMATCH = "fact_recompute_mismatch"
#: Phase 1i section 1: five new OBSERVED facts (a reader-visible unit error, a
#: role word bound to the wrong key, a summary that does not hold for every
#: estimate, a stated change that the printed numbers do not show, estimators
#: of one estimand whose SEs disagree by >5x) and two PENDING figure-side
#: facts. All seven are recorded and reported; they become fail-closed only
#: after the owner's measurement rule is met (0 labelled production false
#: positives, production-path mutation recall 1.0, 0 probe blocks).
SIGNAL_RAW_IDENTIFIER_IN_PROSE = "raw_identifier_in_prose"
SIGNAL_NUMBER_UNIT_MISMATCH = "number_unit_mismatch"
SIGNAL_KEY_ROLE_MISMATCH = "key_role_mismatch"
SIGNAL_CLAIM_NUMBER_CONFLICT = "claim_number_conflict"
SIGNAL_ESTIMATOR_DISAGREEMENT = "estimator_disagreement"
SIGNAL_FIGURE_ENCODING_CONFLICT = "figure_encoding_conflict"
#: Phase 1j WP3: the fact-sheet role check (src/fact_sheet.py). One observed
#: fact; the variant (population, role, record, display) is in each finding.
SIGNAL_FACT_ROLE_MISMATCH = "fact_role_mismatch"
#: Phase 1j observed facts: recorded, counted, reported, non-blocking until the
#: measurement rule is met (WP8 mutation evidence on the passing tag).
PHASE1J_OBSERVED_FACTS: tuple[str, ...] = (SIGNAL_FACT_ROLE_MISMATCH,)

#: Phase 1i observed facts: recorded, counted, reported, non-blocking.
PHASE1I_OBSERVED_FACTS: tuple[str, ...] = (
    SIGNAL_RAW_IDENTIFIER_IN_PROSE,
    SIGNAL_NUMBER_UNIT_MISMATCH,
    SIGNAL_KEY_ROLE_MISMATCH,
    SIGNAL_CLAIM_NUMBER_CONFLICT,
    SIGNAL_ESTIMATOR_DISAGREEMENT,
)

#: Phase 1i pending facts: figure-side observations under the same measurement
#: rule (figure_label_collision was already pending in Phase 1f).
PHASE1I_PENDING_FACTS: tuple[str, ...] = (
    SIGNAL_FIGURE_LABEL_COLLISION,
    SIGNAL_FIGURE_ENCODING_CONFLICT,
)

#: Phase 1g observed facts: reported, counted, and promoted only after the
#: section-1 measurement rule is met.
PHASE1G_OBSERVED_FACTS: tuple[str, ...] = (
    SIGNAL_TABLE_OVERFLOW,
    SIGNAL_TABLE_TEXT_MISMATCH,
    SIGNAL_IMPOSSIBLE_VALUE,
    SIGNAL_IDENTIFIER_IN_DISPLAY,
    SIGNAL_DISPLAY_CLAIM_FALSE,
    SIGNAL_FIGURE_AUDIT_INCOMPLETE,
    SIGNAL_THRESHOLD_MISMATCH,
    SIGNAL_NUMBER_SPACING,
    SIGNAL_SOFTWARE_VERSION_MISMATCH,
    SIGNAL_PIPELINE_VOCABULARY,
    SIGNAL_CITATION_SUBJECT_MISSING,
)

#: Phase 1h section 1 observed facts (recorded, non-blocking until measured).
PHASE1H_OBSERVED_FACTS: tuple[str, ...] = (
    SIGNAL_DISPLAY_NOTE_FALSE,
    SIGNAL_DISPLAY_NUMBER_CONFLICT,
    SIGNAL_FIGURE_DATA_CLIPPED,
)

#: Facts the owner approved under a measurement condition (Phase 1f sections
#: 1/Q27/Q29): each becomes fail-closed after its production false-positive
#: rate is 0 and its production-path mutation recall is 1.0.  Recorded here so
#: the release decision can name them; promotion is one tuple edit and the
#: Phase 1f report records the measurements that justify it.
PHASE1F_PENDING_FACTS: tuple[str, ...] = (
    # figure_caption_encoding_mismatch was promoted on 2026-11-03 (0 production
    # FPs, production-path mutation recall 1.0); it is no longer pending.
    SIGNAL_FIGURE_LABEL_COLLISION,
    SIGNAL_CLAIM_RULE_VIOLATION,
    SIGNAL_RUNNING_HEAD_INVALID,
    SIGNAL_FIGURE_FONT_TOO_SMALL,
    SIGNAL_FIGURE_RAW_CODE,
    SIGNAL_FIGURE_NUMBERING,
    SIGNAL_FIGURE_UNCITED,
    SIGNAL_FIGURE_DEGENERATE,
    SIGNAL_FIGURE_DUPLICATE,
)

#: The in-pipeline finalize (§3) did not complete. "The release renderer did
#: not run" is not a content finding with a false-positive rate; it is the
#: absence of the render that produces the released PDF.
SIGNAL_FINALIZE_ERROR = "finalize_error"
SIGNAL_BATTERY_ERROR = "battery_error"
SIGNAL_CHECK_ERRORS = "check_errors"
SIGNAL_TRUNCATED_OUTPUT = "truncated_output"
SIGNAL_REVIEW_GATE_FAILED = "review_gate_failed"
SIGNAL_REVIEW_GATE_ERROR = "review_gate_error"
SIGNAL_CRITIC_NOT_PASS = "critic_not_pass"
SIGNAL_RUN_ERRORS = "run_errors"
SIGNAL_VERIFICATION_DISABLED = "verification_disabled"

#: Signalled facts, in the order they appear in ``reasons``. The order is
#: fixed so two runs with the same facts produce byte-identical reasons.
SIGNAL_ORDER: tuple[str, ...] = (
    SIGNAL_ENVIRONMENT_MISSING,
    SIGNAL_PRIMARY_ANALYSIS_FAILED,
    SIGNAL_LATEX_ERRORS_AFTER_REPAIR,
    SIGNAL_RAW_KEY_IN_PDF,
    SIGNAL_UNRESOLVED_REFERENCE,
    SIGNAL_UNKNOWN_VALUE_IN_PRIMARY_CLAIM,
    SIGNAL_PLACEHOLDER_TEXT,
    SIGNAL_ASSISTANT_TEXT,
    SIGNAL_COUNT_AS_DECIMAL,
    SIGNAL_CODE_IDENTIFIER_IN_PROSE,
    SIGNAL_CITATION_OUTSIDE_BIBLIOGRAPHY,
    SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT,
    SIGNAL_RUNNING_HEAD_INVALID,
    SIGNAL_TRANSFORM_NOT_APPLIED,
    SIGNAL_FIGURE_CAPTION_ENCODING_MISMATCH,
    SIGNAL_FIGURE_LABEL_COLLISION,
    SIGNAL_CLAIM_RULE_VIOLATION,
    SIGNAL_FIGURE_FONT_TOO_SMALL,
    SIGNAL_FIGURE_RAW_CODE,
    SIGNAL_FIGURE_NUMBERING,
    SIGNAL_FIGURE_UNCITED,
    SIGNAL_FIGURE_DEGENERATE,
    SIGNAL_FIGURE_DUPLICATE,
    SIGNAL_FIGURE_CAPTION_MISMATCH,
    SIGNAL_FIGURE_NOT_RENDERED,
    SIGNAL_FIGURE_METADATA_MISSING,
    SIGNAL_REQUIRED_DISPLAY_MISSING,
    SIGNAL_REFERENCE_NOT_VERIFIED,
    SIGNAL_FINALIZE_ERROR,
    SIGNAL_BATTERY_ERROR,
    SIGNAL_CHECK_ERRORS,
    SIGNAL_TRUNCATED_OUTPUT,
    SIGNAL_CRITICAL_FINDINGS,
    SIGNAL_REVIEW_GATE_ERROR,
    SIGNAL_REVIEW_GATE_FAILED,
    SIGNAL_CRITIC_NOT_PASS,
    SIGNAL_RUN_ERRORS,
    SIGNAL_VERIFICATION_DISABLED,
    SIGNAL_TABLE_OVERFLOW,
    SIGNAL_TABLE_TEXT_MISMATCH,
    SIGNAL_IMPOSSIBLE_VALUE,
    SIGNAL_IDENTIFIER_IN_DISPLAY,
    SIGNAL_DISPLAY_CLAIM_FALSE,
    SIGNAL_FIGURE_AUDIT_INCOMPLETE,
    SIGNAL_THRESHOLD_MISMATCH,
    SIGNAL_NUMBER_SPACING,
    SIGNAL_SOFTWARE_VERSION_MISMATCH,
    SIGNAL_PIPELINE_VOCABULARY,
    SIGNAL_CITATION_SUBJECT_MISSING,
    # Phase 1j Part 3: citation fidelity at release (owner-approved 2026-11-07).
    SIGNAL_CITATION_FIDELITY_UNAVAILABLE,
    SIGNAL_CITATION_FIDELITY_UNJUDGED_EXCESSIVE,
    SIGNAL_CITATION_DROP_NOT_APPLIED,
    SIGNAL_SPEC_VARIABLE_SUBSTITUTED,
    # Phase 1h section 1: observed-and-reported facts.
    SIGNAL_DISPLAY_NOTE_FALSE,
    SIGNAL_DISPLAY_NUMBER_CONFLICT,
    SIGNAL_FIGURE_DATA_CLIPPED,
    # Phase 1h section 3: the two blocking-from-the-start unknowns.
    SIGNAL_CHECK_BATTERY_ERROR,
    SIGNAL_FACT_RECOMPUTE_MISMATCH,
    # Phase 1i section 1: observed/pending facts.
    SIGNAL_RAW_IDENTIFIER_IN_PROSE,
    SIGNAL_NUMBER_UNIT_MISMATCH,
    SIGNAL_KEY_ROLE_MISMATCH,
    SIGNAL_CLAIM_NUMBER_CONFLICT,
    SIGNAL_ESTIMATOR_DISAGREEMENT,
    SIGNAL_FIGURE_ENCODING_CONFLICT,
    # Phase 1j WP3: observed.
    SIGNAL_FACT_ROLE_MISMATCH,
)

#: Fail-closed by default. "The verification did not run" is not a finding
#: with a false-positive rate; it is the absence of verification, and a run
#: whose verification did not run may not be reported as clean.
DEFAULT_FAIL_CLOSED_ON: tuple[str, ...] = (SIGNAL_BATTERY_ERROR,)

#: Phase 1e §1 owner-approved facts (2026-11-02). Fail-closed by approval, in
#: every release decision, regardless of `verification.release_policy`: the
#: owner's instruction is that an observed defect of these kinds blocks. The
#: policy list still names them so run_status.json shows them in
#: `fail_closed_on`, and a future owner decision can move one back to
#: report-only by editing this tuple deliberately.
APPROVED_FAIL_CLOSED_ON: tuple[str, ...] = (
    SIGNAL_PRIMARY_ANALYSIS_FAILED,
    SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT,
    SIGNAL_ASSISTANT_TEXT,
    SIGNAL_COUNT_AS_DECIMAL,
    SIGNAL_CODE_IDENTIFIER_IN_PROSE,
    SIGNAL_CITATION_OUTSIDE_BIBLIOGRAPHY,
    SIGNAL_FIGURE_NOT_RENDERED,
    SIGNAL_FIGURE_METADATA_MISSING,
    SIGNAL_REQUIRED_DISPLAY_MISSING,
    # Phase 1f section 1: the transformation hash chain is broken. Approved
    # fail-closed unconditionally -- it is an observation, not an opinion.
    SIGNAL_TRANSFORM_NOT_APPLIED,
    # Phase 1f Q27 condition met: production false-positive rate 0 on the 29
    # Phase 1e records (20 hits, 20 true after the helpers' caption rewrite)
    # and production-path mutation recall 1.0 with 0 probe blocks (harness
    # caption_names_undrawn_element row on commit 907ca27/b3509a2). Promoted
    # here only after both measurements; the other pending facts stay advisory.
    SIGNAL_FIGURE_CAPTION_ENCODING_MISMATCH,
    # Phase 1g section 1: approved blocking from the start -- a paper built on a
    # substituted variable answers a question nobody asked.
    SIGNAL_SPEC_VARIABLE_SUBSTITUTED,
    # Phase 1h section 3 (J20): blocking from the start.
    SIGNAL_CHECK_BATTERY_ERROR,
    SIGNAL_FACT_RECOMPUTE_MISMATCH,
    # Phase 1j Part 3 (owner-approved 2026-11-07): release is blocked when the
    # citation-fidelity check did not run (judge unavailable, or more than 10%
    # of the paper's judged calls unjudged) and when a mark-for-dropping
    # citation's drop could not be applied. The parsed unsupported label stays
    # advisory until its false-positive rate is measured (plan section 3).
    SIGNAL_CITATION_FIDELITY_UNAVAILABLE,
    SIGNAL_CITATION_FIDELITY_UNJUDGED_EXCESSIVE,
    SIGNAL_CITATION_DROP_NOT_APPLIED,
)

#: Phase 1g section 1 / Q41: the seven facts that stay blocking. The other two
#: promoted in 1g (table_text_mismatch, figure_duplicate) went back to observed
#: after their false positives were demonstrated.
PHASE1G_PROMOTED_FAIL_CLOSED: tuple[str, ...] = (
    SIGNAL_TABLE_OVERFLOW,
    SIGNAL_IMPOSSIBLE_VALUE,
    SIGNAL_DISPLAY_CLAIM_FALSE,
    SIGNAL_FIGURE_AUDIT_INCOMPLETE,
    SIGNAL_THRESHOLD_MISMATCH,
    SIGNAL_NUMBER_SPACING,
    SIGNAL_SOFTWARE_VERSION_MISMATCH,
)

#: Phase 1j WP2: a sentence that lost its citing author (the sentence opens
#: with a lower-case word in the LaTeX source). Promoted on the WP2 evidence:
#: on the 21 released 1i batch papers the LaTeX check found every
#: deleted-author sentence the Writer-stage diff identifies, each other finding
#: on review is a sentence that really opens lower-case, and deleted-author
#: mutations of the clean papers are all caught with no finding on the
#: unmutated papers (runs/phase1j_sentence_replay.md).
PHASE1J_PROMOTED_FAIL_CLOSED: tuple[str, ...] = (
    SIGNAL_CITATION_SUBJECT_MISSING,
)

#: Run-level fail-closed facts in the shipped Phase 1d-1f policy: an unrun or
#: failed check battery, a finalize that did not complete, a used truncation,
#: an absent environment component, LaTeX errors after repair, a raw key or
#: unresolved reference in the PDF, an unknown value in a primary claim, a
#: placeholder, a figure/caption mismatch and an unverified reference.
RUN_LEVEL_FAIL_CLOSED: tuple[str, ...] = (
    SIGNAL_BATTERY_ERROR,
    SIGNAL_CHECK_BATTERY_ERROR,
    SIGNAL_FINALIZE_ERROR,
    SIGNAL_TRUNCATED_OUTPUT,
    SIGNAL_ENVIRONMENT_MISSING,
    SIGNAL_LATEX_ERRORS_AFTER_REPAIR,
    SIGNAL_RAW_KEY_IN_PDF,
    SIGNAL_UNRESOLVED_REFERENCE,
    SIGNAL_UNKNOWN_VALUE_IN_PRIMARY_CLAIM,
    SIGNAL_PLACEHOLDER_TEXT,
    SIGNAL_FIGURE_CAPTION_MISMATCH,
    SIGNAL_REFERENCE_NOT_VERIFIED,
)

#: Phase 1h section 3 (J27): ONE fail-closed code list, in code, used by every
#: config. A config that names release_policy.fail_closed_on can add known
#: codes but cannot remove one: the 1g tree listed 23 codes in config.yaml and
#: 32 in the batch config, so nine facts blocked only in the batch. A new
#: always-blocking fact is one edit here.
CANONICAL_FAIL_CLOSED_ON: tuple[str, ...] = tuple(
    dict.fromkeys(
        APPROVED_FAIL_CLOSED_ON
        + RUN_LEVEL_FAIL_CLOSED
        + PHASE1G_PROMOTED_FAIL_CLOSED
        + PHASE1J_PROMOTED_FAIL_CLOSED
        + (SIGNAL_FACT_RECOMPUTE_MISMATCH,)
    )
)
DEFAULT_FAIL_CLOSED_ON = CANONICAL_FAIL_CLOSED_ON

RELEASE_CLEAN = "clean"
RELEASE_ADVISORY = "advisory"
RELEASE_BLOCKED = "blocked"


@dataclass(frozen=True)
class Signal:
    """One reason a run is not clean.

    ``blocking`` decides the terminal state; it never changes whether the
    signal is recorded, because an operator reading ``run_status.json`` after
    the fact needs the facts whether or not they stopped anything.
    """

    code: str
    text: str
    blocking: bool
    count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "text": self.text,
            "blocking": self.blocking,
            "count": self.count,
        }


@dataclass(frozen=True)
class ReleaseDecision:
    """The verdict. ``released`` is kept for every existing reader."""

    status: str
    released: bool
    reason: str
    signals: tuple[Signal, ...] = field(default_factory=tuple)
    # Resolved at instantiation, after the canonical list is assembled below.
    fail_closed_on: tuple[str, ...] = field(
        default_factory=lambda: DEFAULT_FAIL_CLOSED_ON
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "released": self.released,
            "reason": self.reason,
            "signals": [s.to_dict() for s in self.signals],
            "fail_closed_on": list(self.fail_closed_on),
            "blocked_by": [s.code for s in self.signals if s.blocking],
        }


def resolve_fail_closed_on(policy: dict[str, Any] | None) -> tuple[str, ...]:
    """Read ``verification.release_policy.fail_closed_on``.

    Absent or null means the module default, so an old ``config.yaml`` (or a
    checkpoint's ``config_snapshot.yaml``) keeps a defined behaviour. An
    unknown code in the list is an operator typo that would silently do
    nothing, so it is dropped and the caller logs it -- see
    :func:`unknown_fail_closed_codes`.
    """
    if not isinstance(policy, dict):
        return DEFAULT_FAIL_CLOSED_ON
    raw = policy.get("fail_closed_on", DEFAULT_FAIL_CLOSED_ON)
    if raw is None:
        return DEFAULT_FAIL_CLOSED_ON
    if isinstance(raw, str):
        raw = [raw]
    known = set(SIGNAL_ORDER)
    return tuple(str(code) for code in raw if str(code) in known)


def unknown_fail_closed_codes(policy: dict[str, Any] | None) -> list[str]:
    """Codes named in the policy that this build does not implement."""
    if not isinstance(policy, dict):
        return []
    raw = policy.get("fail_closed_on", DEFAULT_FAIL_CLOSED_ON)
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    known = set(SIGNAL_ORDER)
    return [str(code) for code in raw if str(code) not in known]


def truncation_release_count(records: Iterable[dict] | None) -> int:
    """How many truncations are release evidence (Phase 1d §1).

    A truncation blocks only when the content of the truncated response was
    actually used. A record whose partial response a later successful retry
    replaced is logged and does not count. A record that does not say
    (an old checkpoint) counts as used: unknown is not clean.
    """
    used = 0
    for record in records or ():
        if not isinstance(record, dict):
            continue
        if record.get("replaced_by_retry"):
            continue
        if record.get("disposition") == "truncated_output_replaced":
            continue
        if record.get("used", True):
            used += 1
    return used


def truncation_summary(records: Iterable[dict] | None) -> dict[str, Any]:
    """The per-call truncation ledger, summarised for run_status.json."""
    kept = [record for record in (records or ()) if isinstance(record, dict)]
    used = [r for r in kept if not r.get("replaced_by_retry") and r.get("used", True)]
    replaced = [r for r in kept if r.get("replaced_by_retry")]
    return {
        "n_records": len(kept),
        "n_used": len(used),
        "n_replaced": len(replaced),
        "used": used,
        "replaced": replaced,
    }


def _plural(n: int, singular: str, plural: str | None = None) -> str:
    word = singular if n == 1 else (plural or singular + "s")
    return f"{n} {word}"


def decide_release(
    *,
    critical_findings: Sequence[str] = (),
    blocking_codes_hit: Iterable[str] = (),
    battery_error: str | None = None,
    check_error_count: int = 0,
    truncation_count: int = 0,
    review_gate: dict[str, Any] | None = None,
    critic_unverified: bool = False,
    run_errors: Sequence[str] = (),
    verification_enabled: bool = True,
    policy: dict[str, Any] | None = None,
    primary_analysis_failed: bool = False,
    environment_missing: str | None = None,
    latex_errors_after_repair: int = 0,
    raw_key_in_pdf: int = 0,
    unresolved_reference: int = 0,
    unknown_value_in_primary_claim: int = 0,
    placeholder_text: int = 0,
    figure_caption_mismatch: int = 0,
    abstract_missing_primary_result: bool = False,
    assistant_text: int = 0,
    count_as_decimal: int = 0,
    code_identifier_in_prose: int = 0,
    citation_outside_bibliography: int = 0,
    figure_not_rendered: int = 0,
    figure_metadata_missing: int = 0,
    required_display_missing: int = 0,
    running_head_invalid: bool = False,
    transform_not_applied: bool = False,
    figure_caption_encoding_mismatch: int = 0,
    figure_label_collision: int = 0,
    claim_rule_violation: int = 0,
    figure_font_too_small: int = 0,
    figure_raw_code: int = 0,
    figure_numbering: int = 0,
    figure_uncited: int = 0,
    figure_degenerate: int = 0,
    figure_duplicate: int = 0,
    reference_not_verified: int = 0,
    reference_verified_share: float | None = None,
    reference_min_verified_share: float = 0.90,
    finalize_error: str | None = None,
    check_battery_error: str | None = None,
    fact_recompute_mismatch: bool = False,
    table_overflow: int = 0,
    table_text_mismatch: int = 0,
    impossible_value: int = 0,
    identifier_in_display: int = 0,
    display_claim_false: int = 0,
    figure_audit_incomplete: int = 0,
    threshold_mismatch: int = 0,
    number_spacing: int = 0,
    software_version_mismatch: int = 0,
    pipeline_vocabulary: int = 0,
    citation_subject_missing: int = 0,
    # Phase 1j Part 3 (owner-approved 2026-11-07): citation fidelity at release.
    citation_fidelity_judge_unavailable: bool = False,
    citation_fidelity_unjudged_excessive: bool = False,
    citation_drop_not_applied: bool | int = False,
    spec_variable_substituted: bool = False,
    display_note_false: int = 0,
    display_number_conflict: int = 0,
    figure_data_clipped: int = 0,
    raw_identifier_in_prose: int = 0,
    number_unit_mismatch: int = 0,
    key_role_mismatch: int = 0,
    fact_role_mismatch: int = 0,
    claim_number_conflict: int = 0,
    estimator_disagreement: int = 0,
    figure_encoding_conflict: int = 0,
) -> ReleaseDecision:
    """Decide whether a verified run may be called finished.

    Parameters are observations, in the order ``_run_verifying`` makes them:

    ``critical_findings``
        Codes of the ``severity="critical"`` invariant findings.
    ``blocking_codes_hit``
        The subset of those whose code is listed in
        ``verification.blocking_codes`` (or every one of them when
        ``verification.blocking`` is true). This is the only content path
        that has ever blocked a release, and it still does.
    ``battery_error``
        ``str(exception)`` if the invariant battery raised, else None.
    ``check_error_count``
        Number of individual checks that raised (``INV_CHECK_ERROR``).
    ``truncation_count``
        Number of LLM responses the provider reported as cut off at the
        token ceiling (``ctx.errors`` entries starting
        ``TRUNCATION_ERROR_PREFIX``).
    ``review_gate``
        ``ctx.review_gate_result``; ``{"passed": False}`` or ``{"error": ...}``.
        None when the gate did not run.
    ``critic_unverified``
        True when the Critic never reached PASS and the manuscript carries the
        UNVERIFIED block.
    ``run_errors``
        ``ctx.errors`` as it stood when VERIFYING started.
    ``verification_enabled``
        ``verification.enabled``.
    ``policy``
        The ``verification.release_policy`` mapping.
    ``placeholder_text`` / ``figure_caption_mismatch``
        Counts of the Phase 1d section 1 approved observed facts: a
        placeholder a reader can see, a figure whose recorded metadata names
        a different quantity than its caption or the text.
    ``reference_not_verified`` / ``reference_verified_share``
        References still ``not_found`` after the rewrite rule, and the share
        of the bibliography that verified. A share below 90% is a signal even
        when nothing is ``not_found`` (unresolved network lookups are not
        verified references).
    ``finalize_error``
        ``str(exception)`` when the in-pipeline finalize could not complete.
    ``truncation_count``
        A count of truncations whose truncated content was USED. Callers
        pass :func:`truncation_release_count` so a truncation whose content
        a successful retry replaced is logged but does not block.

    Returns a :class:`ReleaseDecision`. ``status == "clean"`` is reachable
    only when there is no signal at all.
    """
    # Phase 1h section 3 (J27): a config that names NO list uses the single
    # canonical list in code (config.yaml and every round config inherit it,
    # so the 1g "23 codes here / 32 codes there" split cannot recur). A config
    # that still carries an explicit legacy list keeps the archived-run
    # semantics it was captured under: that list plus the owner-approved facts.
    policy_explicit = (
        isinstance(policy, dict)
        and "fail_closed_on" in policy
        and policy.get("fail_closed_on") is not None
    )
    if policy_explicit:
        fail_closed = set(resolve_fail_closed_on(policy)) | set(
            APPROVED_FAIL_CLOSED_ON
        )
    else:
        fail_closed = set(CANONICAL_FAIL_CLOSED_ON) | set(APPROVED_FAIL_CLOSED_ON)

    def blocking(code: str) -> bool:
        return code in fail_closed

    signals: list[Signal] = []

    # Three signals the owner approved as fail-closed on 2026-11-01: they are
    # observations about the run, not detector opinions, so their
    # false-positive rate is zero by construction. An absent environment, an
    # analysis that never produced its estimate, and a document LaTeX still
    # refuses to set are facts.
    if environment_missing:
        signals.append(
            Signal(
                code=SIGNAL_ENVIRONMENT_MISSING,
                text=f"a required component is absent ({environment_missing})",
                blocking=blocking(SIGNAL_ENVIRONMENT_MISSING),
            )
        )

    if primary_analysis_failed:
        signals.append(
            Signal(
                code=SIGNAL_PRIMARY_ANALYSIS_FAILED,
                text=(
                    "the primary analysis produced no estimate, so there is "
                    "nothing to report"
                ),
                blocking=blocking(SIGNAL_PRIMARY_ANALYSIS_FAILED),
            )
        )

    if latex_errors_after_repair:
        signals.append(
            Signal(
                code=SIGNAL_LATEX_ERRORS_AFTER_REPAIR,
                text=(
                    f"{_plural(latex_errors_after_repair, 'LaTeX error')} "
                    "remained after the repair loop"
                ),
                blocking=blocking(SIGNAL_LATEX_ERRORS_AFTER_REPAIR),
                count=latex_errors_after_repair,
            )
        )

    if raw_key_in_pdf:
        signals.append(
            Signal(
                code=SIGNAL_RAW_KEY_IN_PDF,
                text=(
                    f"{_plural(raw_key_in_pdf, 'raw key string')} printed in "
                    "the PDF as text"
                ),
                blocking=blocking(SIGNAL_RAW_KEY_IN_PDF),
                count=raw_key_in_pdf,
            )
        )

    if unresolved_reference:
        signals.append(
            Signal(
                code=SIGNAL_UNRESOLVED_REFERENCE,
                text=(
                    f"{_plural(unresolved_reference, 'unresolved reference or citation')} "
                    "in the compiled document"
                ),
                blocking=blocking(SIGNAL_UNRESOLVED_REFERENCE),
                count=unresolved_reference,
            )
        )

    if unknown_value_in_primary_claim:
        signals.append(
            Signal(
                code=SIGNAL_UNKNOWN_VALUE_IN_PRIMARY_CLAIM,
                text=(
                    f"{_plural(unknown_value_in_primary_claim, 'unknown value')} "
                    "in a primary claim or the abstract"
                ),
                blocking=blocking(SIGNAL_UNKNOWN_VALUE_IN_PRIMARY_CLAIM),
                count=unknown_value_in_primary_claim,
            )
        )

    if placeholder_text:
        signals.append(
            Signal(
                code=SIGNAL_PLACEHOLDER_TEXT,
                text=(
                    f"{_plural(placeholder_text, 'placeholder string')} in the "
                    "manuscript (for example 'Author, U.', 'TODO', 'TBD')"
                ),
                blocking=blocking(SIGNAL_PLACEHOLDER_TEXT),
                count=placeholder_text,
            )
        )

    if abstract_missing_primary_result:
        signals.append(
            Signal(
                code=SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT,
                text=(
                    "the abstract does not state the primary estimate and its "
                    "interval from its own keys"
                ),
                blocking=blocking(SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT),
            )
        )

    if assistant_text:
        signals.append(
            Signal(
                code=SIGNAL_ASSISTANT_TEXT,
                text=(
                    f"{_plural(assistant_text, 'span')} of text addressed to a "
                    "user or editor, or about a rewrite, in the manuscript"
                ),
                blocking=blocking(SIGNAL_ASSISTANT_TEXT),
                count=assistant_text,
            )
        )

    if count_as_decimal:
        signals.append(
            Signal(
                code=SIGNAL_COUNT_AS_DECIMAL,
                text=(
                    f"{_plural(count_as_decimal, 'integer-valued count')} "
                    "printed with decimals"
                ),
                blocking=blocking(SIGNAL_COUNT_AS_DECIMAL),
                count=count_as_decimal,
            )
        )

    if code_identifier_in_prose:
        signals.append(
            Signal(
                code=SIGNAL_CODE_IDENTIFIER_IN_PROSE,
                text=(
                    f"{_plural(code_identifier_in_prose, 'code identifier')} "
                    "(function, module, library name or error string) in "
                    "reader-visible prose"
                ),
                blocking=blocking(SIGNAL_CODE_IDENTIFIER_IN_PROSE),
                count=code_identifier_in_prose,
            )
        )

    if citation_outside_bibliography:
        signals.append(
            Signal(
                code=SIGNAL_CITATION_OUTSIDE_BIBLIOGRAPHY,
                text=(
                    f"{_plural(citation_outside_bibliography, 'plain-text citation')} "
                    "in the manuscript with no bibliography entry"
                ),
                blocking=blocking(SIGNAL_CITATION_OUTSIDE_BIBLIOGRAPHY),
                count=citation_outside_bibliography,
            )
        )

    if running_head_invalid:
        signals.append(
            Signal(
                code=SIGNAL_RUNNING_HEAD_INVALID,
                text=(
                    "the running head is not its own field of at most 50 "
                    "characters of whole words (cut with an ellipsis)"
                ),
                blocking=blocking(SIGNAL_RUNNING_HEAD_INVALID),
            )
        )

    if figure_not_rendered:
        signals.append(
            Signal(
                code=SIGNAL_FIGURE_NOT_RENDERED,
                text=(
                    f"{_plural(figure_not_rendered, 'figure')} whose caption is "
                    "missing from its page or whose image leaves the text block"
                ),
                blocking=blocking(SIGNAL_FIGURE_NOT_RENDERED),
                count=figure_not_rendered,
            )
        )

    if figure_metadata_missing:
        signals.append(
            Signal(
                code=SIGNAL_FIGURE_METADATA_MISSING,
                text=(
                    f"{_plural(figure_metadata_missing, 'figure')} whose sidecar "
                    "does not record the model, estimand, sample/partition, n "
                    "and plotted values"
                ),
                blocking=blocking(SIGNAL_FIGURE_METADATA_MISSING),
                count=figure_metadata_missing,
            )
        )

    if required_display_missing:
        signals.append(
            Signal(
                code=SIGNAL_REQUIRED_DISPLAY_MISSING,
                text=(
                    f"{_plural(required_display_missing, 'required display')} "
                    "missing from the main text"
                ),
                blocking=blocking(SIGNAL_REQUIRED_DISPLAY_MISSING),
                count=required_display_missing,
            )
        )

    # Phase 1f section 2.2: the manuscript transformation chain did not carry
    # each step's output into the next step. Approved fail-closed.
    if transform_not_applied:
        signals.append(
            Signal(
                code=SIGNAL_TRANSFORM_NOT_APPLIED,
                text=(
                    "a manuscript transformation's output is not the input of "
                    "the next step (the transform chain is broken)"
                ),
                blocking=blocking(SIGNAL_TRANSFORM_NOT_APPLIED),
            )
        )

    for _code, _count, _text in (
        (
            SIGNAL_FIGURE_CAPTION_ENCODING_MISMATCH,
            figure_caption_encoding_mismatch,
            "figure title/note names an element the helper did not draw",
        ),
        (
            SIGNAL_FIGURE_LABEL_COLLISION,
            figure_label_collision,
            "figure labels collide with the data region or with each other",
        ),
        (
            SIGNAL_CLAIM_RULE_VIOLATION,
            claim_rule_violation,
            "approved claim rule still violated after the repair",
        ),
        (SIGNAL_FIGURE_FONT_TOO_SMALL, figure_font_too_small, "figure font below the APA floor"),
        (SIGNAL_FIGURE_RAW_CODE, figure_raw_code, "figure shows a raw code or label"),
        (SIGNAL_FIGURE_NUMBERING, figure_numbering, "figure numbering is wrong"),
        (SIGNAL_FIGURE_UNCITED, figure_uncited, "figure is never cited in the text"),
        (SIGNAL_FIGURE_DEGENERATE, figure_degenerate, "figure has no drawable content"),
        (SIGNAL_FIGURE_DUPLICATE, figure_duplicate, "two figures are duplicates"),
    ):
        if _count:
            signals.append(
                Signal(
                    code=_code,
                    text=f"{_plural(int(_count), 'occurrence')}: {_text}",
                    blocking=blocking(_code),
                    count=int(_count),
                )
            )

    for _code, _count, _text in (
        (SIGNAL_TABLE_OVERFLOW, table_overflow, "a table does not fit the page"),
        (
            SIGNAL_TABLE_TEXT_MISMATCH,
            table_text_mismatch,
            "a table's PDF text disagrees with its JSON",
        ),
        (SIGNAL_IMPOSSIBLE_VALUE, impossible_value, "a display value is outside its domain"),
        (
            SIGNAL_IDENTIFIER_IN_DISPLAY,
            identifier_in_display,
            "a display shows a raw code or internal identifier",
        ),
        (
            SIGNAL_DISPLAY_CLAIM_FALSE,
            display_claim_false,
            "the text says a placed display is missing",
        ),
        (
            SIGNAL_FIGURE_AUDIT_INCOMPLETE,
            figure_audit_incomplete,
            "a placed figure has no completed collision audit",
        ),
        (
            SIGNAL_THRESHOLD_MISMATCH,
            threshold_mismatch,
            "a drawn threshold differs from the stated rule",
        ),
        (SIGNAL_NUMBER_SPACING, number_spacing, "a word is joined to a decimal"),
        (
            SIGNAL_SOFTWARE_VERSION_MISMATCH,
            software_version_mismatch,
            "a stated software version differs from the environment record",
        ),
        (
            SIGNAL_PIPELINE_VOCABULARY,
            pipeline_vocabulary,
            "pipeline-internal vocabulary is visible to the reader",
        ),
        (
            SIGNAL_CITATION_SUBJECT_MISSING,
            citation_subject_missing,
            "a sentence lost its citation subject in the rewrite",
        ),
    ):
        if _count:
            signals.append(
                Signal(
                    code=_code,
                    text=f"{_plural(int(_count), 'occurrence')}: {_text}",
                    blocking=blocking(_code),
                    count=int(_count),
                )
            )

    for _code, _count, _text in (
        (SIGNAL_DISPLAY_NOTE_FALSE, display_note_false, "a title or note names a statistic, column or series the display does not show"),
        (SIGNAL_DISPLAY_NUMBER_CONFLICT, display_number_conflict, "one quantity is printed with two values"),
        (SIGNAL_FIGURE_DATA_CLIPPED, figure_data_clipped, "a plotted point or interval lies outside the axis limits"),
        # Phase 1i section 1 observed facts (recorded and reported).
        (SIGNAL_RAW_IDENTIFIER_IN_PROSE, raw_identifier_in_prose, "a raw variable, item or pipeline identifier is visible to the reader"),
        (SIGNAL_NUMBER_UNIT_MISMATCH, number_unit_mismatch, "a printed value's unit contradicts its recorded unit"),
        (SIGNAL_KEY_ROLE_MISMATCH, key_role_mismatch, "a sentence binds a threshold, cutoff, n or interval to the wrong kind of key"),
        (SIGNAL_FACT_ROLE_MISMATCH, fact_role_mismatch, "a sentence binds a fact in a role or for a group the fact sheet says it is not"),
        (SIGNAL_CLAIM_NUMBER_CONFLICT, claim_number_conflict, "a summary claim does not hold for the numbers it summarizes"),
        (SIGNAL_ESTIMATOR_DISAGREEMENT, estimator_disagreement, "estimators of one estimand report standard errors that disagree by more than 5x"),
        (SIGNAL_FIGURE_ENCODING_CONFLICT, figure_encoding_conflict, "a figure's encoding conflicts with its recorded metadata"),
    ):
        if _count:
            signals.append(
                Signal(
                    code=_code,
                    text=f"{_plural(int(_count), 'occurrence')}: {_text}",
                    blocking=blocking(_code),
                    count=int(_count),
                )
            )

    # Phase 1j Part 3: the citation-fidelity check not running, the unjudged rate
    # over the release limit, and a mark-for-dropping citation whose drop could
    # not be applied. A parsed unsupported label is not here (rule 5).
    for _code, _flag, _text in (
        (
            SIGNAL_CITATION_FIDELITY_UNAVAILABLE,
            citation_fidelity_judge_unavailable,
            "the citation-fidelity judge did not run, so no citation was checked",
        ),
        (
            SIGNAL_CITATION_FIDELITY_UNJUDGED_EXCESSIVE,
            citation_fidelity_unjudged_excessive,
            "more than 10% of the citation-fidelity judge calls were unjudged",
        ),
        (
            SIGNAL_CITATION_DROP_NOT_APPLIED,
            citation_drop_not_applied,
            "a citation marked for dropping could not be dropped mechanically",
        ),
    ):
        if _flag:
            # Round eight (2026-11-09, N9 Part 4 item 3): the drop-not-applied
            # signal carries the finding's real count. Nothing else changes:
            # the code still blocks exactly as before.
            count = 0
            if (
                _code == SIGNAL_CITATION_DROP_NOT_APPLIED
                and isinstance(_flag, int)
                and not isinstance(_flag, bool)
            ):
                count = int(_flag)
            signals.append(
                Signal(
                    code=_code,
                    text=_text,
                    blocking=blocking(_code),
                    count=count,
                )
            )

    if spec_variable_substituted:
        signals.append(
            Signal(
                code=SIGNAL_SPEC_VARIABLE_SUBSTITUTED,
                text=(
                    "the analytic input substitutes a variable for the one the "
                    "locked spec declares"
                ),
                blocking=blocking(SIGNAL_SPEC_VARIABLE_SUBSTITUTED),
            )
        )

    if figure_caption_mismatch:
        signals.append(
            Signal(
                code=SIGNAL_FIGURE_CAPTION_MISMATCH,
                text=(
                    f"{_plural(figure_caption_mismatch, 'figure')} whose recorded "
                    "metadata disagrees with its caption or the text"
                ),
                blocking=blocking(SIGNAL_FIGURE_CAPTION_MISMATCH),
                count=figure_caption_mismatch,
            )
        )

    reference_facts: list[str] = []
    if reference_not_verified:
        reference_facts.append(
            f"{_plural(reference_not_verified, 'reference')} still not found "
            "after the rewrite rule"
        )
    if (
        reference_verified_share is not None
        and reference_verified_share < reference_min_verified_share
    ):
        reference_facts.append(
            f"{reference_verified_share:.0%} of references verified "
            f"(target {reference_min_verified_share:.0%})"
        )
    if reference_facts:
        signals.append(
            Signal(
                code=SIGNAL_REFERENCE_NOT_VERIFIED,
                text="; ".join(reference_facts),
                blocking=blocking(SIGNAL_REFERENCE_NOT_VERIFIED),
                count=reference_not_verified,
            )
        )

    if finalize_error:
        signals.append(
            Signal(
                code=SIGNAL_FINALIZE_ERROR,
                text=f"in-pipeline finalize did not complete ({finalize_error})",
                blocking=blocking(SIGNAL_FINALIZE_ERROR),
            )
        )

    if battery_error:
        signals.append(
            Signal(
                code=SIGNAL_BATTERY_ERROR,
                text=f"invariant battery did not complete ({battery_error})",
                blocking=blocking(SIGNAL_BATTERY_ERROR),
            )
        )

    if check_battery_error:
        signals.append(
            Signal(
                code=SIGNAL_CHECK_BATTERY_ERROR,
                text=f"a finalize check battery did not complete ({check_battery_error})",
                blocking=blocking(SIGNAL_CHECK_BATTERY_ERROR),
            )
        )

    if fact_recompute_mismatch:
        signals.append(
            Signal(
                code=SIGNAL_FACT_RECOMPUTE_MISMATCH,
                text=(
                    "the release-time recompute disagrees with the stored "
                    "release facts (the paper's facts do not reproduce from "
                    "the files the reader gets)"
                ),
                blocking=blocking(SIGNAL_FACT_RECOMPUTE_MISMATCH),
            )
        )

    if check_error_count > 0:
        signals.append(
            Signal(
                code=SIGNAL_CHECK_ERRORS,
                text=f"{_plural(check_error_count, 'invariant check')} raised",
                blocking=blocking(SIGNAL_CHECK_ERRORS),
                count=check_error_count,
            )
        )

    if truncation_count > 0:
        signals.append(
            Signal(
                code=SIGNAL_TRUNCATED_OUTPUT,
                text=(
                    f"{_plural(truncation_count, 'LLM response')} cut off at "
                    "the token ceiling (provider-reported stop reason); the "
                    "truncated content was used"
                ),
                blocking=blocking(SIGNAL_TRUNCATED_OUTPUT),
                count=truncation_count,
            )
        )

    blocking_hits = sorted(set(blocking_codes_hit))
    if critical_findings:
        codes = sorted(set(critical_findings))
        suffix = f"; release-blocking: {', '.join(blocking_hits)}" if blocking_hits else ""
        signals.append(
            Signal(
                code=SIGNAL_CRITICAL_FINDINGS,
                text=f"{_plural(len(codes), 'critical invariant finding')}"
                f" ({', '.join(codes)}){suffix}",
                blocking=bool(blocking_hits) or blocking(SIGNAL_CRITICAL_FINDINGS),
                count=len(codes),
            )
        )

    gate = review_gate or {}
    if gate.get("error"):
        signals.append(
            Signal(
                code=SIGNAL_REVIEW_GATE_ERROR,
                text=f"review gate raised ({gate['error']})",
                blocking=blocking(SIGNAL_REVIEW_GATE_ERROR),
            )
        )
    elif gate.get("passed") is False:
        score = gate.get("final_score")
        detail = f", score {score:.2f}" if isinstance(score, (int, float)) else ""
        signals.append(
            Signal(
                code=SIGNAL_REVIEW_GATE_FAILED,
                text=f"review gate did not pass{detail}",
                blocking=blocking(SIGNAL_REVIEW_GATE_FAILED),
            )
        )

    if critic_unverified:
        signals.append(
            Signal(
                code=SIGNAL_CRITIC_NOT_PASS,
                text=(
                    "critic verdict was not PASS (the UNVERIFIED notice is in "
                    "the review packet, review_packet.md, not in the paper)"
                ),
                blocking=blocking(SIGNAL_CRITIC_NOT_PASS),
            )
        )

    if run_errors:
        signals.append(
            Signal(
                code=SIGNAL_RUN_ERRORS,
                text=f"{_plural(len(run_errors), 'error')} recorded during the run",
                blocking=blocking(SIGNAL_RUN_ERRORS),
                count=len(run_errors),
            )
        )

    if not verification_enabled:
        signals.append(
            Signal(
                code=SIGNAL_VERIFICATION_DISABLED,
                text="verification was disabled, so nothing checked the manuscript",
                blocking=blocking(SIGNAL_VERIFICATION_DISABLED),
            )
        )

    order = {code: i for i, code in enumerate(SIGNAL_ORDER)}
    signals.sort(key=lambda s: order.get(s.code, len(order)))

    blocked = [s for s in signals if s.blocking]
    if blocked:
        status = RELEASE_BLOCKED
    elif signals:
        status = RELEASE_ADVISORY
    else:
        status = RELEASE_CLEAN

    return ReleaseDecision(
        status=status,
        released=status != RELEASE_BLOCKED,
        reason="clean" if status == RELEASE_CLEAN else "; ".join(s.text for s in signals),
        signals=tuple(signals),
        fail_closed_on=tuple(sorted(fail_closed)),
    )

# ---------------------------------------------------------------------------
# Phase 1e §2.2: the primary analysis comes from the locked spec
# ---------------------------------------------------------------------------

#: Result-key values that mean "this required result carries an error". The
#: analysis helpers record failures in several shapes across phases; an error
#: is never a result, so each shape is a failed primary analysis.
_ERROR_VALUES: frozenset[str] = frozenset(
    {"error", "failed", "failure", "exception", "timeout", "not_estimable"}
)


def _walk_result_path(root: Any, path: str) -> tuple[bool, Any]:
    """(found, value) for a dotted artifact path.

    The spec may name a key as results.estimates.ate (the same path
    numbers.tex uses) or relative to results (estimates.ate). A missing path
    is (False, None); a present None is (True, None) and the caller decides
    that None is not a result.
    """
    text = str(path or "").strip()
    if not text:
        return False, None
    if text.startswith("results."):
        text = text[len("results."):]
    elif text == "results":
        return True, root
    node = root
    for part in text.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return False, None
    return True, node


def _value_is_error(value: Any) -> tuple[bool, str]:
    """Whether a required result value is an error instead of a result."""
    if value is None:
        return True, "missing"
    if isinstance(value, bool):
        return False, ""
    if isinstance(value, str):
        lowered = value.strip().lower()
        if not lowered:
            return True, "empty"
        if (
            lowered.startswith(("error", "traceback", "exception", "failed"))
            or "not estimable" in lowered
            or "not executed" in lowered
        ):
            return True, "error string"
        return False, ""
    if isinstance(value, dict):
        for key in ("error", "exception", "traceback"):
            if key in value and value[key]:
                return True, "carries an error"
        if "errors" in value and value["errors"]:
            return True, "carries errors"
        if "status" in value and str(value["status"]).lower() in _ERROR_VALUES:
            return True, "status is failed"
        # Phase 1e: a required key can be a container of per-group results
        # (P6_invariance by sex and SES); a nested error/status inside it is
        # still a failed primary analysis.
        for nested in value.values():
            if isinstance(nested, (dict, list)):
                is_error, why = _value_is_error(nested)
                if is_error:
                    return True, "nested " + why
        return False, ""
    if isinstance(value, list):
        for nested in value:
            if isinstance(nested, (dict, list)):
                is_error, why = _value_is_error(nested)
                if is_error:
                    return True, "nested " + why
        return False, ""
    return False, ""


_DISPLAY_PRODUCER_ERROR_RE = re.compile(
    r"^\s*(?:analyst\s*[:/]\s*)?(?:psy_)?(?:fig(?:ure)?|tab(?:le)?)[A-Za-z0-9_.-]*\s+"
    r"(?:failed|error)\b",
    re.IGNORECASE,
)


def _is_display_producer_error(message: object) -> bool:
    """True when an error names a failed display/figure/table producer.

    Round 3 psy_els recorded "psy_fig2_dif failed: item label looks like a raw
    variable code ..." and "psy_fig_a1_loadings failed: ...". Those are
    secondary-display failures, not analysis errors: the primary-analysis
    docstring already rules that a failed secondary display is not the primary
    analysis failing. Keep them recorded (release signals read them) but never
    attribute them to the primary analysis.
    """
    return bool(_DISPLAY_PRODUCER_ERROR_RE.match(str(message or "")))


def primary_analysis_status(
    spec: dict[str, Any] | None,
    results: dict[str, Any] | None,
) -> dict[str, Any]:
    """§2.2: does the locked spec's primary analysis have its results?

    The locked spec declares primary_analysis: {method: <id>, result_keys:
    [<artifact path>, ...]}. If any required key is missing, None or carries
    an error, the primary analysis failed and the cell may not release a
    paper. This is the spec-level replacement for the Phase 1b heuristic
    "some estimate somewhere exists": the heuristic cannot tell an ITR cell
    that produced a policy value from an invariance cell whose ladder never
    ran.

    A spec with no primary_analysis (an older snapshot) returns
    declared=False, failed=False and the caller keeps the heuristic, so a
    checkpoint written before this field existed still resumes.

    Returns a JSON-ready dict:
        {declared, method, required_keys, missing_keys, error_keys, failed,
         fallback_used, detail}
    """
    spec = spec if isinstance(spec, dict) else {}
    results = results if isinstance(results, dict) else {}
    declaration = spec.get("primary_analysis")
    if not isinstance(declaration, dict):
        return {
            "declared": False,
            "method": None,
            "required_keys": [],
            "missing_keys": [],
            "error_keys": [],
            "failed": False,
            "fallback_used": True,
            "detail": "the spec declares no primary_analysis; heuristic in use",
        }
    method = str(declaration.get("method") or "").strip() or None
    required = declaration.get("result_keys") or declaration.get("required_keys") or []
    if isinstance(required, str):
        required = [required]
    required = [str(key).strip() for key in required if str(key).strip()]
    missing: list[str] = []
    errored: list[str] = []
    unrelated_errors: list[str] = []
    for path in required:
        found, value = _walk_result_path(results, path)
        if not found:
            missing.append(path)
            continue
        is_error, _why = _value_is_error(value)
        if is_error:
            errored.append(path)
    # Optional run-level error gate: "require_no_error" means the run may not
    # record any analysis error while this primary analysis is claimed.
    require_no_error = bool(declaration.get("require_no_error"))
    all_run_errors: list[str] = []
    if require_no_error:
        raw_errors = results.get("errors")
        if isinstance(raw_errors, list):
            all_run_errors = [str(item) for item in raw_errors if str(item).strip()]
        elif isinstance(raw_errors, dict):
            all_run_errors = [
                str(key) + ": " + str(value)
                for key, value in raw_errors.items()
                if value
            ]
        for key in ("error", "analysis_error"):
            if results.get(key):
                all_run_errors.append(str(results.get(key)))
    # Phase 1h section 3 (J1): match an error to the primary analysis by the
    # spec's method id and its own primary key paths only. The 1f rule counted
    # any message containing the word "primary", so the ROC helper's refusal
    # ("the model the text calls primary/best ...") blocked a cell whose four
    # primary keys were all present. The word "primary" is never a match token.
    # A failed secondary display is NOT the primary analysis failing.
    run_errors = []
    unrelated_errors: list[str] = []
    key_tokens: set[str] = set()
    for path in required:
        stem = re.sub(r"^results\.", "", str(path).strip()).lower()
        if not stem:
            continue
        key_tokens.add(stem)
        for part in re.split(r"[.\[\]/]", stem):
            part = part.strip()
            if len(part) >= 3:
                key_tokens.add(part)
                key_tokens.add(part.replace("_", " "))
                key_tokens.add(part.replace("-", " "))
    method_token = re.sub(r"\s+", " ", str(method or "").lower()).strip()
    tokens = {token for token in key_tokens if " " in token or len(token) >= 3}
    if method_token:
        tokens.add(method_token)
        tokens.add(method_token.replace("_", " "))
        tokens.add(method_token.replace("_", ""))
    for message in all_run_errors:
        # Round 3: a display-producer refusal is a secondary failure, never the
        # primary analysis failing (this function's own documented rule). Keep
        # it recorded as unrelated so release signals still see it.
        if _is_display_producer_error(message):
            unrelated_errors.append(message)
            continue
        lowered = re.sub(r"\s+", " ", str(message).lower())
        if any(token in lowered for token in tokens if token):
            run_errors.append(message)
        else:
            unrelated_errors.append(message)
    # Optional estimator requirement: the spec names the estimator it locked
    # ("WLSMV") and the artifact must report it.
    requirement = declaration.get("estimator_requirement")
    estimator_ok: bool | None = None
    estimator_detail = ""
    if isinstance(requirement, dict):
        estimator_path = str(requirement.get("path") or "").strip()
        expected_estimator = requirement.get("equals")
        if estimator_path:
            found, value = _walk_result_path(results, estimator_path)
            if not found or value is None:
                estimator_ok = False
                estimator_detail = "estimator path missing: " + estimator_path
            elif expected_estimator is not None and str(value) != str(expected_estimator):
                estimator_ok = False
                estimator_detail = (
                    "estimator is "
                    + repr(str(value))
                    + ", the spec locked "
                    + repr(str(expected_estimator))
                )
            else:
                estimator_ok = True
    if not required:
        return {
            "declared": True,
            "method": method,
            "required_keys": [],
            "missing_keys": [],
            "error_keys": [],
            "failed": False,
            "unrelated_errors": unrelated_errors,
            "fallback_used": False,
            "detail": (
                "primary_analysis declares a method but no result_keys; the "
                "declaration is incomplete, not failed"
            ),
        }
    failed = bool(missing or errored or run_errors or estimator_ok is False)
    parts: list[str] = []
    if missing:
        parts.append("missing " + ", ".join(missing))
    if errored:
        parts.append("error in " + ", ".join(errored))
    if run_errors:
        parts.append("the run recorded " + str(len(run_errors)) + " error(s)")
    if estimator_detail:
        parts.append(estimator_detail)
    if unrelated_errors:
        parts.append(
            str(len(unrelated_errors))
            + " recorded error(s) were not attributed to it"
        )
    return {
        "declared": True,
        "method": method,
        "required_keys": required,
        "missing_keys": missing,
        "error_keys": errored,
        "require_no_error": require_no_error,
        "run_errors": run_errors,
        "unrelated_errors": unrelated_errors,
        "estimator_requirement": requirement if isinstance(requirement, dict) else None,
        "estimator_ok": estimator_ok,
        "failed": failed,
        "fallback_used": False,
        "detail": (
            ("primary analysis '" + (method or "?") + "' failed: " + "; ".join(parts))
            if failed
            else (
                "primary analysis '" + (method or "?") + "' produced its keys"
                + ("; " + "; ".join(parts) if parts else "")
            )
        ),
    }


# ---------------------------------------------------------------------------
# Phase 1e §1/§2: the finalize result -> decide_release observations
# ---------------------------------------------------------------------------

#: New Phase 1e facts counted from check findings (a fail-closed flag in
#: finalize's result is set by exactly one producing check module).
PHASE1E_COUNT_FACTS: tuple[str, ...] = (
    SIGNAL_ASSISTANT_TEXT,
    SIGNAL_COUNT_AS_DECIMAL,
    SIGNAL_CODE_IDENTIFIER_IN_PROSE,
    SIGNAL_CITATION_OUTSIDE_BIBLIOGRAPHY,
    SIGNAL_FIGURE_NOT_RENDERED,
    SIGNAL_FIGURE_METADATA_MISSING,
    SIGNAL_REQUIRED_DISPLAY_MISSING,
)

#: New Phase 1e facts that are booleans.
PHASE1E_BOOLEAN_FACTS: tuple[str, ...] = (
    SIGNAL_PRIMARY_ANALYSIS_FAILED,
    SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT,
    SIGNAL_RUNNING_HEAD_INVALID,
)


def observations_from_finalize(finalize_result: dict[str, Any] | None) -> dict[str, Any]:
    """Map a finalize result to decide_release keyword arguments.

    finalize.py is the single place that runs the deterministic checks; the
    orchestrator should not re-derive fact counts by hand (that is how a
    produced fact goes unread). This helper returns exactly the Phase 1e
    keyword arguments and nothing else, so a caller can merge it with the
    Phase 1d observations and call decide_release with both.

    A fact whose flag is set but whose count is absent counts as 1: the flag
    is the observation, the count is only detail.
    """
    result = finalize_result if isinstance(finalize_result, dict) else {}
    flags = result.get("fail_closed") or {}
    by_code = ((result.get("checks") or {}).get("by_code")) or {}
    obs: dict[str, Any] = {}
    for code in PHASE1E_COUNT_FACTS:
        observed = bool(flags.get(code))
        count = int(by_code.get(code) or 0)
        obs[code] = count if observed and count else (1 if observed else 0)
    # Phase 1h section 3 (J20): the two unknowns that used to stop at
    # finalize.json. A check battery that did not complete and a release-time
    # recompute that disagrees with the stored facts both block the release.
    obs[SIGNAL_CHECK_BATTERY_ERROR] = result.get("check_battery_error")
    released_check = result.get("released_fact_check") or {}
    obs[SIGNAL_FACT_RECOMPUTE_MISMATCH] = bool(
        result.get("fact_recompute_mismatch")
        or (
            isinstance(released_check, dict)
            and bool(released_check.get("mismatches"))
        )
        or (isinstance(released_check, dict) and bool(released_check.get("error")))
    )
    # Phase 1h section 3 (J1/J19): the single required-display producer's list
    # is the fact and its count. Falling back to checks.by_code keeps an old
    # finalize record (pre-1h) observable instead of silently unread.
    display_status = result.get("display_status")
    if isinstance(display_status, dict) and isinstance(
        display_status.get("missing"), list
    ):
        obs[SIGNAL_REQUIRED_DISPLAY_MISSING] = len(display_status["missing"])
    primary = result.get("primary_analysis") or {}
    obs[SIGNAL_PRIMARY_ANALYSIS_FAILED] = bool(
        flags.get(SIGNAL_PRIMARY_ANALYSIS_FAILED) or primary.get("failed")
    )
    obs[SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT] = bool(
        flags.get(SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT)
    )
    obs[SIGNAL_RUNNING_HEAD_INVALID] = bool(flags.get(SIGNAL_RUNNING_HEAD_INVALID))
    # Phase 1f section 2.2: the transformation hash chain. A broken chain is an
    # observed fact from finalize; a chain that did not record at all is "not
    # applied" too -- an unreadable transform record is not evidence that the
    # text carried forward.
    transforms = result.get("transforms") or {}
    obs[SIGNAL_TRANSFORM_NOT_APPLIED] = bool(
        flags.get(SIGNAL_TRANSFORM_NOT_APPLIED)
        or (isinstance(transforms, dict) and transforms.get("broken"))
    )
    for code in (
        SIGNAL_FIGURE_CAPTION_ENCODING_MISMATCH,
        SIGNAL_FIGURE_LABEL_COLLISION,
        SIGNAL_CLAIM_RULE_VIOLATION,
        SIGNAL_FIGURE_FONT_TOO_SMALL,
        SIGNAL_FIGURE_RAW_CODE,
        SIGNAL_FIGURE_NUMBERING,
        SIGNAL_FIGURE_UNCITED,
        SIGNAL_FIGURE_DEGENERATE,
        SIGNAL_FIGURE_DUPLICATE,
    ):
        observed = bool(flags.get(code))
        count = int(by_code.get(code) or 0)
        obs[code] = count if observed and count else (1 if observed else 0)
    for code in PHASE1G_OBSERVED_FACTS:
        observed = bool(flags.get(code))
        count = int(by_code.get(code) or 0)
        obs[code] = count if observed and count else (1 if observed else 0)
    for code in PHASE1H_OBSERVED_FACTS:
        observed = bool(flags.get(code))
        count = int(by_code.get(code) or 0)
        obs[code] = count if observed and count else (1 if observed else 0)
    # Phase 1i section 1: five observed facts and two pending figure facts.
    for code in PHASE1I_OBSERVED_FACTS + PHASE1I_PENDING_FACTS + PHASE1J_OBSERVED_FACTS:
        observed = bool(flags.get(code))
        count = int(by_code.get(code) or 0)
        obs[code] = count if observed and count else (1 if observed else 0)
    # Phase 1j round three (review, 2026-11-07): the three citation-fidelity
    # facts are set in finalize's fail_closed dict but were never mapped into
    # the decide_release observations, so a released paper could carry them
    # (the H1 wiring defect for these codes). They are booleans: the fact is
    # whether the check did not run, not a count. Mapping the keyword here also
    # makes release_invariant_violations see a released run that carries one.
    for code in (
        SIGNAL_CITATION_FIDELITY_UNAVAILABLE,
        SIGNAL_CITATION_FIDELITY_UNJUDGED_EXCESSIVE,
    ):
        keyword = APPROVED_FACT_KEYWORDS.get(code, code)
        obs[keyword] = bool(obs.get(keyword)) or bool(flags.get(code))
    # Round eight (2026-11-09, N9 Part 4 item 3): the drop-not-applied fact is
    # carried with the citation reader's real count instead of a boolean; the
    # fact still blocks exactly as before, only its count changes.
    drop_count = 0
    fidelity = result.get("citation_fidelity") or {}
    if isinstance(fidelity, dict):
        for signal in fidelity.get("signals") or []:
            if (
                isinstance(signal, dict)
                and signal.get("code") == SIGNAL_CITATION_DROP_NOT_APPLIED
            ):
                drop_count = max(drop_count, int(signal.get("n") or 0))
    if not drop_count:
        for finding in (result.get("checks") or {}).get("findings") or []:
            if (
                isinstance(finding, dict)
                and finding.get("code") == SIGNAL_CITATION_DROP_NOT_APPLIED
            ):
                drop_count = max(drop_count, int(finding.get("count") or 0))
    keyword = APPROVED_FACT_KEYWORDS.get(
        SIGNAL_CITATION_DROP_NOT_APPLIED, SIGNAL_CITATION_DROP_NOT_APPLIED
    )
    obs[keyword] = (
        drop_count
        if drop_count
        else (1 if flags.get(SIGNAL_CITATION_DROP_NOT_APPLIED) else 0)
    )
    return obs



# ---------------------------------------------------------------------------
# Phase 1f section 2.2: "released means no fact", enforced in code
# ---------------------------------------------------------------------------

class ReleaseInvariantError(RuntimeError):
    """A run was about to be released while an approved fail-closed fact held.

    Raised by the orchestrator before it writes run_status.json (the status is
    written first with the violation, then the error is raised) so a wiring gap
    like Phase 1e's H1 can never again produce a released paper: the run ends
    ABORTED with the violation named in its status file.
    """

    def __init__(self, violations: dict[str, Any]):
        self.violations = dict(violations)
        detail = ", ".join(
            f"{code}={value}" for code, value in sorted(self.violations.items())
        )
        super().__init__("release invariant violated: " + detail)


#: The decide_release keyword that observes each approved fact.  A fact whose
#: code is not one of these is not observable by the release decision at all,
#: which is the H1 wiring defect in its purest form; a test asserts that every
#: code in APPROVED_FAIL_CLOSED_ON appears here.
APPROVED_FACT_KEYWORDS: dict[str, str] = {
    SIGNAL_PRIMARY_ANALYSIS_FAILED: "primary_analysis_failed",
    SIGNAL_ENVIRONMENT_MISSING: "environment_missing",
    SIGNAL_PLACEHOLDER_TEXT: "placeholder_text",
    SIGNAL_FIGURE_CAPTION_MISMATCH: "figure_caption_mismatch",
    SIGNAL_REFERENCE_NOT_VERIFIED: "reference_not_verified",
    SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT: "abstract_missing_primary_result",
    SIGNAL_ASSISTANT_TEXT: "assistant_text",
    SIGNAL_COUNT_AS_DECIMAL: "count_as_decimal",
    SIGNAL_CODE_IDENTIFIER_IN_PROSE: "code_identifier_in_prose",
    SIGNAL_CITATION_OUTSIDE_BIBLIOGRAPHY: "citation_outside_bibliography",
    # Phase 1j WP2: promoted to blocking (PHASE1J_PROMOTED_FAIL_CLOSED).
    SIGNAL_CITATION_SUBJECT_MISSING: "citation_subject_missing",
    SIGNAL_FIGURE_NOT_RENDERED: "figure_not_rendered",
    SIGNAL_FIGURE_METADATA_MISSING: "figure_metadata_missing",
    SIGNAL_REQUIRED_DISPLAY_MISSING: "required_display_missing",
    SIGNAL_TRANSFORM_NOT_APPLIED: "transform_not_applied",
    # truncation_count is the decide_release keyword for this fact; without the
    # mapping the released-means-no-fact invariant could not see a truncation
    # (verifier producer-coverage defect).
    SIGNAL_TRUNCATED_OUTPUT: "truncation_count",
    SIGNAL_FIGURE_CAPTION_ENCODING_MISMATCH: "figure_caption_encoding_mismatch",
    SIGNAL_FIGURE_LABEL_COLLISION: "figure_label_collision",
    SIGNAL_CLAIM_RULE_VIOLATION: "claim_rule_violation",
    SIGNAL_RUNNING_HEAD_INVALID: "running_head_invalid",
    SIGNAL_FIGURE_FONT_TOO_SMALL: "figure_font_too_small",
    SIGNAL_FIGURE_RAW_CODE: "figure_raw_code",
    SIGNAL_FIGURE_NUMBERING: "figure_numbering",
    SIGNAL_FIGURE_UNCITED: "figure_uncited",
    SIGNAL_FIGURE_DEGENERATE: "figure_degenerate",
    SIGNAL_FIGURE_DUPLICATE: "figure_duplicate",
    SIGNAL_SPEC_VARIABLE_SUBSTITUTED: "spec_variable_substituted",
    SIGNAL_BATTERY_ERROR: "battery_error",
    SIGNAL_CHECK_BATTERY_ERROR: "check_battery_error",
    SIGNAL_FACT_RECOMPUTE_MISMATCH: "fact_recompute_mismatch",
    SIGNAL_FINALIZE_ERROR: "finalize_error",
    SIGNAL_LATEX_ERRORS_AFTER_REPAIR: "latex_errors_after_repair",
    SIGNAL_RAW_KEY_IN_PDF: "raw_key_in_pdf",
    SIGNAL_UNRESOLVED_REFERENCE: "unresolved_reference",
    SIGNAL_UNKNOWN_VALUE_IN_PRIMARY_CLAIM: "unknown_value_in_primary_claim",
    SIGNAL_TABLE_OVERFLOW: "table_overflow",
    SIGNAL_TABLE_TEXT_MISMATCH: "table_text_mismatch",
    SIGNAL_IMPOSSIBLE_VALUE: "impossible_value",
    SIGNAL_DISPLAY_CLAIM_FALSE: "display_claim_false",
    SIGNAL_FIGURE_AUDIT_INCOMPLETE: "figure_audit_incomplete",
    SIGNAL_THRESHOLD_MISMATCH: "threshold_mismatch",
    SIGNAL_NUMBER_SPACING: "number_spacing",
    SIGNAL_SOFTWARE_VERSION_MISMATCH: "software_version_mismatch",
    SIGNAL_FIGURE_DUPLICATE: "figure_duplicate",
    # Phase 1j Part 3 (owner-approved 2026-11-07): citation fidelity at release.
    SIGNAL_CITATION_FIDELITY_UNAVAILABLE: "citation_fidelity_judge_unavailable",
    SIGNAL_CITATION_FIDELITY_UNJUDGED_EXCESSIVE: "citation_fidelity_unjudged_excessive",
    SIGNAL_CITATION_DROP_NOT_APPLIED: "citation_drop_not_applied",
}


def approved_fact_observations(
    observations: dict[str, Any] | None,
    fail_closed_codes: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Reduce a decide_release observation mapping to the fail-closed facts.

    Every requested fact is present in the result, with 0/False when the
    observation mapping does not mention it. A caller must therefore pass the
    SAME mapping it gave to decide_release; a fact that is absent from it shows
    up as 0, and the wiring test catches the real gap (a producer whose fact
    never reaches the decision).

    'fail_closed_codes' defaults to the owner-approved set. The orchestrator
    passes the approved set plus the run's own policy list, so the invariant is
    checked against exactly the facts this run would block on.
    """
    observed = observations or {}
    codes = tuple(
        fail_closed_codes
        if fail_closed_codes is not None
        else APPROVED_FAIL_CLOSED_ON
    )
    facts: dict[str, Any] = {}
    for code in codes:
        keyword = APPROVED_FACT_KEYWORDS.get(code, code)
        facts[code] = observed.get(keyword, observed.get(code, 0))
    return facts


def release_invariant_violations(
    released: bool,
    observations: dict[str, Any] | None,
    fail_closed_codes: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Facts that were observed while the run still called itself released.

    This is the "released means no fact" invariant from Phase 1f section 2.2.
    It is checked against the fail-closed fact set, not against whichever facts
    the caller happened to pass to decide_release, so a policy entry that was
    omitted cannot hide a fact: the observation still has to reach the decision,
    and the decision still has to block.
    """
    if not released:
        return {}
    facts = approved_fact_observations(observations, fail_closed_codes)
    violations: dict[str, Any] = {}
    for code, value in facts.items():
        if isinstance(value, bool):
            if value:
                violations[code] = True
        else:
            try:
                if float(value or 0) > 0:
                    violations[code] = value
            except (TypeError, ValueError):
                violations[code] = value
    return violations


def fail_closed_fact_codes(policy: dict[str, Any] | None = None) -> tuple[str, ...]:
    """Every fact this run blocks on: owner-approved plus policy-listed.

    decide_release already unions these two sets internally; exposing the union
    lets the orchestrator check the same closed set it just decided with.
    """
    policy_explicit = (
        isinstance(policy, dict)
        and "fail_closed_on" in policy
        and policy.get("fail_closed_on") is not None
    )
    if policy_explicit:
        codes = list(APPROVED_FAIL_CLOSED_ON)
        for code in resolve_fail_closed_on(policy):
            if code not in codes:
                codes.append(code)
        return tuple(codes)
    return CANONICAL_FAIL_CLOSED_ON

