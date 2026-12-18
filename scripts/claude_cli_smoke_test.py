#!/usr/bin/env python3
"""Optional live smoke test for the subscription-based Claude Code CLI backend.

Executes ONLY after:
  1. Verifying that the official Claude Code CLI is installed and `claude auth status`
     confirms an active first-party Claude subscription login (rejecting API keys,
     apiKeyHelper, Console-only logins, and third-party cloud providers).
  2. Confirming that paid extra usage is disabled (or explicitly authorized by the user)
     via `--confirm-extra-usage-disabled` or `CLAUDE_CONFIRM_EXTRA_USAGE_DISABLED=true`.

Runs two minimal 1-turn verification prompts (never launches the research pipeline):
  - `claude-sonnet-5-5`: "Return exactly SONNET_TEST_OK"
  - `claude-haiku-5-5`:  "Return exactly HAIKU_TEST_OK"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.claude_cli_backend import (  # noqa: E402
    CLAUDE_HAIKU_5_5,
    CLAUDE_SONNET_5_5,
    ClaudeBackendConfig,
    ClaudeBackendError,
    call_claude_detailed,
    verify_claude_cli_ready,
)

SONNET_SMOKE_PROMPT = "Return exactly SONNET_TEST_OK"
HAIKU_SMOKE_PROMPT = "Return exactly HAIKU_TEST_OK"


def _extra_usage_confirmed(flag_confirmed: bool) -> bool:
    if flag_confirmed:
        return True
    raw = os.environ.get("CLAUDE_CONFIRM_EXTRA_USAGE_DISABLED", "").strip().lower()
    return raw in {"1", "true", "yes"}


def run_live_smoke_tests(*, confirm_extra_usage_disabled: bool = False) -> dict[str, object]:
    """Verify subscription preflight + billing confirmation and run Sonnet/Haiku smoke checks."""
    cfg = ClaudeBackendConfig.from_env(backend="cli")
    preflight = verify_claude_cli_ready(cfg)

    if not _extra_usage_confirmed(confirm_extra_usage_disabled):
        raise RuntimeError(
            "Refusing to send live prompts before paid extra-usage safeguard confirmation. "
            "Verify in https://claude.ai/settings/usage that paid Extra Usage is disabled "
            "(or explicitly authorized), then re-run with --confirm-extra-usage-disabled "
            "or CLAUDE_CONFIRM_EXTRA_USAGE_DISABLED=true."
        )

    sonnet_res = call_claude_detailed(
        prompt=SONNET_SMOKE_PROMPT,
        model=CLAUDE_SONNET_5_5,
        backend="cli",
        use_cache=False,
    )
    if sonnet_res.text.strip() != "SONNET_TEST_OK":
        raise RuntimeError(
            f"Unexpected Sonnet 5.5 smoke output: {sonnet_res.text.strip()!r} "
            "(expected 'SONNET_TEST_OK')."
        )

    haiku_res = call_claude_detailed(
        prompt=HAIKU_SMOKE_PROMPT,
        model=CLAUDE_HAIKU_5_5,
        backend="cli",
        use_cache=False,
    )
    if haiku_res.text.strip() != "HAIKU_TEST_OK":
        raise RuntimeError(
            f"Unexpected Haiku 5.5 smoke output: {haiku_res.text.strip()!r} "
            "(expected 'HAIKU_TEST_OK')."
        )

    return {
        "preflight": {
            "claude_code_version": preflight.claude_code_version,
            "auth_method": preflight.auth_method,
            "api_provider": preflight.api_provider,
            "subscription_type": preflight.subscription_type,
            "stripped_env_vars": list(preflight.stripped_env_vars),
        },
        "sonnet_5_5": {
            "output": sonnet_res.text.strip(),
            "requested_model": sonnet_res.metadata.requested_model,
            "actual_model": sonnet_res.metadata.actual_model,
            "input_tokens": sonnet_res.metadata.total_prompt_tokens,
            "output_tokens": sonnet_res.metadata.output_tokens,
            "billed_cost_usd": sonnet_res.metadata.billed_cost_usd,
            "estimated_api_equivalent_cost_usd": sonnet_res.metadata.estimated_api_equivalent_cost_usd,
        },
        "haiku_5_5": {
            "output": haiku_res.text.strip(),
            "requested_model": haiku_res.metadata.requested_model,
            "actual_model": haiku_res.metadata.actual_model,
            "input_tokens": haiku_res.metadata.total_prompt_tokens,
            "output_tokens": haiku_res.metadata.output_tokens,
            "billed_cost_usd": haiku_res.metadata.billed_cost_usd,
            "estimated_api_equivalent_cost_usd": haiku_res.metadata.estimated_api_equivalent_cost_usd,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Optional live smoke test for subscription-based Claude Code CLI backend."
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Verify Claude CLI installation, version, and subscription auth status without sending prompts.",
    )
    parser.add_argument(
        "--confirm-extra-usage-disabled",
        action="store_true",
        help="Confirm you have verified paid Extra Usage is disabled (or explicitly authorized) in Claude settings.",
    )
    args = parser.parse_args()

    try:
        cfg = ClaudeBackendConfig.from_env(backend="cli")
        preflight = verify_claude_cli_ready(cfg)
        print(
            json.dumps(
                {
                    "status": "preflight_ok",
                    "claude_code_version": preflight.claude_code_version,
                    "auth_method": preflight.auth_method,
                    "api_provider": preflight.api_provider,
                    "subscription_type": preflight.subscription_type,
                    "stripped_env_vars": list(preflight.stripped_env_vars),
                },
                indent=2,
            )
        )
        if args.preflight_only:
            return 0
        summary = run_live_smoke_tests(
            confirm_extra_usage_disabled=bool(args.confirm_extra_usage_disabled)
        )
        print(json.dumps({"status": "live_smoke_ok", **summary}, indent=2))
        return 0
    except (ClaudeBackendError, RuntimeError) as exc:
        print(f"[claude_cli_smoke_test] STOPPED SAFELY: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
