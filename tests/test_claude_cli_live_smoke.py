"""Opt-in pytest wrapper for the live Claude Code CLI subscription smoke test.

Skipped automatically during standard offline `pytest` runs unless BOTH:
  - `RUN_CLAUDE_CLI_LIVE_SMOKE=1` is set in the environment, AND
  - `CLAUDE_CONFIRM_EXTRA_USAGE_DISABLED=true` is set after verifying subscription auth.
"""
from __future__ import annotations

import os

import pytest

from scripts.claude_cli_smoke_test import run_live_smoke_tests
from src.claude_cli_backend import ClaudeBackendError, verify_claude_cli_ready


@pytest.mark.integration
def test_optional_live_claude_cli_smoke() -> None:
    if os.environ.get("RUN_CLAUDE_CLI_LIVE_SMOKE", "").strip() not in {"1", "true", "yes"}:
        pytest.skip(
            "Live Claude CLI smoke test is opt-in; set RUN_CLAUDE_CLI_LIVE_SMOKE=1 and "
            "CLAUDE_CONFIRM_EXTRA_USAGE_DISABLED=true (or run scripts/claude_cli_smoke_test.py)."
        )
    try:
        verify_claude_cli_ready()
    except ClaudeBackendError as exc:
        pytest.fail(f"Subscription preflight failed before live smoke execution: {exc}")

    report = run_live_smoke_tests()
    assert report["sonnet_5_5"]["output"] == "SONNET_TEST_OK"  # type: ignore[index]
    assert report["haiku_5_5"]["output"] == "HAIKU_TEST_OK"  # type: ignore[index]
