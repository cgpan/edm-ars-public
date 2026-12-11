"""The release decision (issue 1 of the 2026-10-08 audit).

Before ``src/release.py``, the decision was ``released = not blockers`` where
``blockers`` could only be invariant findings listed in
``verification.blocking_codes``. Four situations the run *knew* about still
ended ``COMPLETED`` with exit code 0:

* a crashed invariant battery, which also reported ``reason: "clean"``;
* a failed review gate;
* a Critic that never reached PASS;
* a non-empty ``ctx.errors``.

These tests pin the new behaviour. Every case is offline and model-free --
the decision function takes observations and returns a verdict.
"""
from __future__ import annotations

import pytest

from src.release import (
    CANONICAL_FAIL_CLOSED_ON,
    DEFAULT_FAIL_CLOSED_ON,
    RELEASE_ADVISORY,
    RELEASE_BLOCKED,
    RELEASE_CLEAN,
    SIGNAL_BATTERY_ERROR,
    SIGNAL_CHECK_BATTERY_ERROR,
    SIGNAL_CHECK_ERRORS,
    SIGNAL_CRITIC_NOT_PASS,
    SIGNAL_CRITICAL_FINDINGS,
    SIGNAL_DISPLAY_CLAIM_FALSE,
    SIGNAL_FACT_RECOMPUTE_MISMATCH,
    SIGNAL_FIGURE_AUDIT_INCOMPLETE,
    SIGNAL_IMPOSSIBLE_VALUE,
    SIGNAL_NUMBER_SPACING,
    SIGNAL_PRIMARY_ANALYSIS_FAILED,
    SIGNAL_REQUIRED_DISPLAY_MISSING,
    SIGNAL_REVIEW_GATE_ERROR,
    SIGNAL_REVIEW_GATE_FAILED,
    SIGNAL_RUN_ERRORS,
    SIGNAL_SOFTWARE_VERSION_MISMATCH,
    SIGNAL_TABLE_OVERFLOW,
    SIGNAL_THRESHOLD_MISMATCH,
    SIGNAL_VERIFICATION_DISABLED,
    decide_release,
    resolve_fail_closed_on,
    unknown_fail_closed_codes,
)


class TestCleanRun:
    def test_nothing_wrong_is_clean(self) -> None:
        d = decide_release()
        assert d.status == RELEASE_CLEAN
        assert d.released is True
        assert d.reason == "clean"
        assert d.signals == ()

    def test_clean_requires_no_signal_at_all(self) -> None:
        # A gate that ran and passed is not a signal.
        d = decide_release(review_gate={"passed": True, "final_score": 7.2})
        assert d.status == RELEASE_CLEAN
        assert d.reason == "clean"


class TestReportedButNotBlocking:
    """Content findings are recorded and do not stop a release by default."""

    def test_critical_findings_are_reported_not_blocking(self) -> None:
        d = decide_release(critical_findings=["INV_PROSE_NUMERAL_UNBOUND"])
        assert d.released is True
        assert d.status == RELEASE_ADVISORY
        assert d.reason != "clean"
        assert "1 critical invariant finding" in d.reason
        assert "INV_PROSE_NUMERAL_UNBOUND" in d.reason

    def test_critical_findings_never_report_as_clean(self) -> None:
        d = decide_release(critical_findings=["INV_MANUSCRIPT_EMPTY"])
        assert d.reason != "clean"

    def test_failed_gate_is_reported_not_blocking(self) -> None:
        d = decide_release(review_gate={"passed": False, "final_score": 4.25})
        assert d.released is True
        assert d.status == RELEASE_ADVISORY
        assert "review gate did not pass" in d.reason
        assert "4.25" in d.reason

    def test_gate_error_is_reported_separately_from_gate_failure(self) -> None:
        d = decide_release(review_gate={"error": "LSAR_HOME not set", "passed": False})
        assert [s.code for s in d.signals] == [SIGNAL_REVIEW_GATE_ERROR]
        assert "LSAR_HOME not set" in d.reason

    def test_critic_not_pass_is_reported(self) -> None:
        d = decide_release(critic_unverified=True)
        assert d.status == RELEASE_ADVISORY
        assert "UNVERIFIED" in d.reason

    def test_run_errors_are_reported_with_their_count(self) -> None:
        d = decide_release(run_errors=["boom", "bang"])
        assert d.status == RELEASE_ADVISORY
        assert "2 errors" in d.reason
        assert d.signals[0].count == 2

    def test_check_errors_are_reported(self) -> None:
        d = decide_release(check_error_count=3)
        assert d.status == RELEASE_ADVISORY
        assert "3 invariant checks raised" in d.reason

    def test_disabled_verification_is_not_clean(self) -> None:
        d = decide_release(verification_enabled=False)
        assert d.status == RELEASE_ADVISORY
        assert "disabled" in d.reason


class TestFailClosed:
    def test_crashed_battery_blocks_by_default(self) -> None:
        d = decide_release(battery_error="FileNotFoundError: paper.tex")
        assert d.released is False
        assert d.status == RELEASE_BLOCKED
        assert d.to_dict()["blocked_by"] == [SIGNAL_BATTERY_ERROR]
        assert "did not complete" in d.reason

    def test_default_fail_closed_list_is_the_single_canonical_list(self) -> None:
        # Phase 1h section 3 (J20/J27) supersedes the 1f pin "the default is
        # exactly battery_error": one canonical list, in code, now blocks the
        # approved facts, the seven promoted 1g facts and the two new start-up
        # unknowns in every config, and a config cannot narrow it (so a code
        # promoted by measurement can never be silently un-promoted again).
        assert DEFAULT_FAIL_CLOSED_ON == CANONICAL_FAIL_CLOSED_ON
        assert len(CANONICAL_FAIL_CLOSED_ON) == len(set(CANONICAL_FAIL_CLOSED_ON))
        for code in (
            SIGNAL_BATTERY_ERROR,
            SIGNAL_CHECK_BATTERY_ERROR,
            SIGNAL_FACT_RECOMPUTE_MISMATCH,
            SIGNAL_PRIMARY_ANALYSIS_FAILED,
            SIGNAL_REQUIRED_DISPLAY_MISSING,
            SIGNAL_TABLE_OVERFLOW,
            SIGNAL_IMPOSSIBLE_VALUE,
            SIGNAL_DISPLAY_CLAIM_FALSE,
            SIGNAL_FIGURE_AUDIT_INCOMPLETE,
            SIGNAL_THRESHOLD_MISMATCH,
            SIGNAL_NUMBER_SPACING,
            SIGNAL_SOFTWARE_VERSION_MISMATCH,
        ):
            assert code in CANONICAL_FAIL_CLOSED_ON

    def test_none_policy_uses_default(self) -> None:
        assert resolve_fail_closed_on(None) == DEFAULT_FAIL_CLOSED_ON

    @pytest.mark.parametrize(
        "code",
        [
            SIGNAL_CRITICAL_FINDINGS,
            SIGNAL_CHECK_ERRORS,
            SIGNAL_REVIEW_GATE_FAILED,
            SIGNAL_REVIEW_GATE_ERROR,
            SIGNAL_CRITIC_NOT_PASS,
            SIGNAL_RUN_ERRORS,
            SIGNAL_VERIFICATION_DISABLED,
        ],
    )
    def test_any_signal_can_be_promoted_by_policy(self, code: str) -> None:
        policy = {"fail_closed_on": [code]}
        d = decide_release(
            critical_findings=["INV_X"] if code == SIGNAL_CRITICAL_FINDINGS else [],
            blocking_codes_hit=["INV_X"] if code == SIGNAL_CRITICAL_FINDINGS else [],
            check_error_count=1 if code == SIGNAL_CHECK_ERRORS else 0,
            review_gate=(
                {"passed": False}
                if code == SIGNAL_REVIEW_GATE_FAILED
                else {"error": "x"} if code == SIGNAL_REVIEW_GATE_ERROR else None
            ),
            critic_unverified=code == SIGNAL_CRITIC_NOT_PASS,
            run_errors=["e"] if code == SIGNAL_RUN_ERRORS else [],
            verification_enabled=code != SIGNAL_VERIFICATION_DISABLED,
            policy=policy,
        )
        assert d.released is False, d.reason
        assert d.to_dict()["blocked_by"] == [code]

    def test_unknown_policy_code_is_ignored_and_reported(self) -> None:
        policy = {"fail_closed_on": ["no_such_signal", SIGNAL_RUN_ERRORS]}
        assert unknown_fail_closed_codes(policy) == ["no_such_signal"]
        assert resolve_fail_closed_on(policy) == (SIGNAL_RUN_ERRORS,)
        d = decide_release(run_errors=["e"], battery_error="x", policy=policy)
        # Phase 1h section 3 (J27): a config that still names an explicit legacy
        # list keeps the archived-run semantics (that list plus the owner-
        # approved facts); it replaces the default canonical list. The unknown
        # code contributes nothing and never appears in blocked_by.
        assert d.to_dict()["blocked_by"] == [SIGNAL_RUN_ERRORS]
        assert "no_such_signal" not in d.to_dict()["blocked_by"]

    def test_unknown_policy_code_cannot_block_a_clean_run(self) -> None:
        # The other direction of the same guarantee: an unrecognised code in a
        # config never becomes a blocking fact by itself.
        policy = {"fail_closed_on": ["no_such_signal"]}
        d = decide_release(policy=policy)
        assert d.status == RELEASE_CLEAN
        assert d.to_dict()["blocked_by"] == []

    def test_string_policy_is_accepted(self) -> None:
        d = decide_release(battery_error="x", policy={"fail_closed_on": "battery_error"})
        assert d.released is False


class TestBlockingCodesStillWin:
    def test_invariant_blocker_blocks_even_with_no_policy(self) -> None:
        d = decide_release(
            critical_findings=["INV_LATEX_NO_PDF", "INV_PROSE_NUMERAL_UNBOUND"],
            blocking_codes_hit=["INV_LATEX_NO_PDF"],
        )
        assert d.released is False
        assert d.to_dict()["blocked_by"] == [SIGNAL_CRITICAL_FINDINGS]
        assert "release-blocking: INV_LATEX_NO_PDF" in d.reason

    def test_reason_lists_every_finding_not_just_blockers(self) -> None:
        d = decide_release(
            critical_findings=["INV_A", "INV_B"],
            blocking_codes_hit=["INV_A"],
            run_errors=["e"],
        )
        assert "INV_A" in d.reason and "INV_B" in d.reason
        assert "1 error recorded" in d.reason


class TestDeterminism:
    def test_signal_order_is_fixed(self) -> None:
        d = decide_release(
            critical_findings=["INV_B", "INV_A"],
            battery_error="x",
            run_errors=["e"],
            critic_unverified=True,
            review_gate={"passed": False},
        )
        assert [s.code for s in d.signals] == [
            SIGNAL_BATTERY_ERROR,
            SIGNAL_CRITICAL_FINDINGS,
            SIGNAL_REVIEW_GATE_FAILED,
            SIGNAL_CRITIC_NOT_PASS,
            SIGNAL_RUN_ERRORS,
        ]

    def test_same_inputs_same_reason(self) -> None:
        kwargs = dict(critical_findings=["INV_B", "INV_A"], run_errors=["e"])
        assert decide_release(**kwargs).reason == decide_release(**kwargs).reason

    def test_to_dict_is_json_serialisable(self) -> None:
        import json

        d = decide_release(critical_findings=["INV_A"], run_errors=["e"])
        json.dumps(d.to_dict())
