"""Unit tests for the subscription-based Claude Code CLI backend (`CLAUDE_BACKEND=cli`).

All tests in this module run 100% offline using mocked subprocesses and SDK stubs
($0.00 API spend; zero live network or CLI invocations).

Covers:
  1. Successful Claude Sonnet 5.5 (`claude-sonnet-5-5`) execution.
  2. Successful Claude Haiku 5.5 (`claude-haiku-5-5`) sync + async execution.
  3. Multiline prompts, LaTeX/shell metacharacters via stdin, and >32 KiB system prompts.
  4. Chinese and English Unicode text preservation.
  5. Structured JSON output (outer CLI envelope vs inner model JSON + schema validation).
  6. Missing CLI installation handling.
  7. Invalid / logged-out / expired authentication handling (no automatic retries).
  8. Conflicting API, apiKeyHelper, Console-only, and third-party cloud credentials
     (environment sanitization without mutating `os.environ` + auth status rejection).
  9. Subscription quota exhaustion handling (clear stop, zero retries).
 10. Subprocess timeout handling and clean process-group termination.
 11. Malformed and empty/refused CLI responses.
 12. Model unavailability, unpinned alias rejection, and silent model-substitution guard.
 13. Strict prevention of automatic paid Anthropic API fallback.
 14. Preservation of the existing DeepSeek backend across `Phase2LLMRouter` & `BaseAgent`.
 15. Backend switching (`CLAUDE_BACKEND=cli` vs `CLAUDE_BACKEND=api`), concurrency semaphore,
     opt-in SHA-256 caching, unsupported parameter enforcement, reproducibility logging,
     and resumable workflow checkpointing.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from qmars.kernel import UnifiedLLMRouter
from src.agents.base import BaseAgent
from src.claude_cli_backend import (
    CLAUDE_HAIKU_5_5,
    CLAUDE_SONNET_5_5,
    CONFLICTING_CLI_ENV_VARS,
    SYSTEM_PROMPT_FILE_THRESHOLD_BYTES,
    ClaudeAuthenticationError,
    ClaudeBackendConfig,
    ClaudeBackendConfigError,
    ClaudeCLINotFoundError,
    ClaudeConflictingCredentialsError,
    ClaudeEmptyResponseError,
    ClaudeMalformedResponseError,
    ClaudeModelUnavailableError,
    ClaudePolicyError,
    ClaudeSubscriptionQuotaError,
    ClaudeTimeoutError,
    ClaudeWorkflowCheckpoint,
    UnsupportedClaudeParameterError,
    build_sanitized_cli_env,
    call_claude,
    call_claude_async,
    call_claude_detailed,
    call_claude_json,
    compute_claude_cache_key,
    resolve_claude_backend,
    verify_claude_cli_ready,
)
from src.cost import cost_usd, load_pricing, load_usage, root_config, summarize
from src.research.llm_router import Phase2LLMRouter

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Mock Subprocess Harness Helpers
# ---------------------------------------------------------------------------


def _auth_json(
    *,
    logged_in: bool = True,
    auth_method: str = "claude.ai",
    api_provider: str = "firstParty",
    subscription_type: str | None = "max",
) -> str:
    return json.dumps(
        {
            "loggedIn": logged_in,
            "authMethod": auth_method,
            "apiProvider": api_provider,
            "subscriptionType": subscription_type,
            "loginExpiresAt": "2027-01-15T00:00:00Z",
        }
    )


def _cli_result_json(
    result_text: str | None = "OK",
    *,
    model: str = CLAUDE_SONNET_5_5,
    is_error: bool = False,
    subtype: str = "success",
    stop_reason: str = "end_turn",
    input_tokens: int = 120,
    output_tokens: int = 35,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
    total_cost_usd: float = 0.00059,
    structured_output: Any = None,
    api_error_status: int | None = None,
    errors: list[str] | None = None,
    req_uuid: str = "req-uuid-1234",
    session_id: str = "sess-uuid-5678",
) -> str:
    payload: dict[str, Any] = {
        "type": "result",
        "subtype": subtype,
        "uuid": req_uuid,
        "session_id": session_id,
        "duration_ms": 840,
        "duration_api_ms": 790,
        "is_error": is_error,
        "num_turns": 1,
        "stop_reason": stop_reason,
        "total_cost_usd": total_cost_usd,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": cache_read_tokens,
            "cache_creation_input_tokens": cache_creation_tokens,
        },
        "modelUsage": {
            model: {
                "inputTokens": input_tokens,
                "outputTokens": output_tokens,
                "cacheReadInputTokens": cache_read_tokens,
                "cacheCreationInputTokens": cache_creation_tokens,
                "costUSD": total_cost_usd,
            }
        },
    }
    if result_text is not None:
        payload["result"] = result_text
    if structured_output is not None:
        payload["structured_output"] = structured_output
    if api_error_status is not None:
        payload["api_error_status"] = api_error_status
    if errors is not None:
        payload["errors"] = errors
    return json.dumps(payload, ensure_ascii=False)


class _FakeClaudeBinaryHarness:
    """Deterministic fake `subprocess.Popen` driver for `claude` CLI invocations."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        version_stdout: str = "2.1.351 (Claude Code)\n",
        version_rc: int = 0,
        auth_stdout: str | None = None,
        auth_rc: int = 0,
        print_responses: list[tuple[int, str, str]] | None = None,
    ) -> None:
        self.bin_path = tmp_path / "fake_claude"
        self.bin_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.bin_path.chmod(0o755)
        self.version_stdout = version_stdout
        self.version_rc = version_rc
        self.auth_stdout = _auth_json() if auth_stdout is None else auth_stdout
        self.auth_rc = auth_rc
        self.print_responses = list(
            print_responses or [(0, _cli_result_json("SONNET_OK"), "")]
        )
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.active_print_calls = 0
        self.max_observed_concurrency = 0
        self.print_delay_sec = 0.0

    def popen_factory(self, cmd: list[str], **kwargs: Any) -> Any:
        assert kwargs.get("shell") is False, "shell=False must always be enforced"
        rec: dict[str, Any] = {
            "cmd": list(cmd),
            "cwd": kwargs.get("cwd"),
            "env": dict(kwargs.get("env") or {}),
            "start_new_session": kwargs.get("start_new_session"),
            "stdin_bytes": None,
            "cwd_existed_during_call": bool(kwargs.get("cwd") and os.path.isdir(kwargs["cwd"])),
            "system_prompt_file_content": None,
        }
        if "--system-prompt-file" in cmd:
            idx = cmd.index("--system-prompt-file")
            sp_file = Path(cmd[idx + 1])
            if sp_file.is_file():
                rec["system_prompt_file_content"] = sp_file.read_text(encoding="utf-8")

        harness = self

        with self._lock:
            self.calls.append(rec)

        class _FakeProc:
            pid = 42424

            def __init__(self) -> None:
                self.returncode: int | None = None

            def poll(self) -> int | None:
                return self.returncode

            def communicate(
                self, input: bytes | None = None, timeout: float | None = None
            ) -> tuple[bytes, bytes]:
                if input is not None:
                    rec["stdin_bytes"] = input
                if self.returncode is not None:
                    return b"", b""

                if "--version" in cmd:
                    self.returncode = harness.version_rc
                    return harness.version_stdout.encode("utf-8"), b""
                if len(cmd) >= 3 and cmd[1] == "auth" and cmd[2] == "status":
                    self.returncode = harness.auth_rc
                    return harness.auth_stdout.encode("utf-8"), b""

                # Non-interactive `-p` generation call
                with harness._lock:
                    harness.active_print_calls += 1
                    harness.max_observed_concurrency = max(
                        harness.max_observed_concurrency, harness.active_print_calls
                    )
                try:
                    if harness.print_delay_sec > 0:
                        if timeout is not None and harness.print_delay_sec > timeout:
                            time.sleep(min(timeout, 0.05))
                            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
                        time.sleep(harness.print_delay_sec)
                    with harness._lock:
                        rc, out_s, err_s = (
                            harness.print_responses.pop(0)
                            if len(harness.print_responses) > 1
                            else harness.print_responses[0]
                        )
                    self.returncode = rc
                    return out_s.encode("utf-8"), err_s.encode("utf-8")
                finally:
                    with harness._lock:
                        harness.active_print_calls -= 1

            def terminate(self) -> None:
                self.returncode = -15

            def kill(self) -> None:
                self.returncode = -9

            def wait(self, timeout: float | None = None) -> int:
                if self.returncode is None:
                    self.returncode = -15
                return self.returncode

        return _FakeProc()


# ---------------------------------------------------------------------------
# 1 & 2. Sonnet 5.5 and Haiku 5.5 Execution (Sync + Async)
# ---------------------------------------------------------------------------


def test_1_successful_sonnet_5_5_cli_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_file = tmp_path / "audit" / "claude_calls.jsonl"
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (
                0,
                _cli_result_json(
                    "Analysis of research abstract complete.",
                    model=CLAUDE_SONNET_5_5,
                    input_tokens=500,
                    output_tokens=150,
                    cache_read_tokens=1000,
                ),
                "",
            )
        ],
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setenv("CLAUDE_CLI_LOG_PATH", str(log_file))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    response = call_claude(
        prompt="Analyze the following research abstract.",
        model="claude-sonnet-5-5",
        system_prompt="You are a quantitative methodology reviewer.",
        effort="medium",
    )
    assert response == "Analysis of research abstract complete."

    print_calls = [c for c in harness.calls if "-p" in c["cmd"]]
    assert len(print_calls) == 1
    cmd = print_calls[0]["cmd"]
    assert cmd[:10] == [
        str(harness.bin_path),
        "-p",
        "--model",
        "claude-sonnet-5-5",
        "--output-format",
        "json",
        "--tools",
        "",
        "--disallowedTools",
        "mcp__*",
    ]
    assert "--no-session-persistence" in cmd
    assert "--strict-mcp-config" in cmd
    assert "--bare" not in cmd
    assert "--dangerously-skip-permissions" not in cmd
    assert "--effort" in cmd and cmd[cmd.index("--effort") + 1] == "medium"
    assert "--system-prompt" in cmd
    # Prompt passed strictly through stdin, never concatenated into CLI args
    assert "Analyze the following research abstract." not in cmd
    assert print_calls[0]["stdin_bytes"] == b"Analyze the following research abstract."
    assert print_calls[0]["cwd_existed_during_call"] is True
    # Isolated temp dir is cleaned up after exit
    assert not os.path.exists(print_calls[0]["cwd"])

    # Verify audit log metadata (no prompt content, billed_cost_usd == 0.0 vs estimated_api_equivalent)
    logged = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(logged) == 1
    entry = logged[0]
    assert entry["backend"] == "cli"
    assert entry["requested_model"] == "claude-sonnet-5-5"
    assert entry["actual_model"] == "claude-sonnet-5-5"
    assert entry["claude_code_version"] == "2.1.351"
    assert entry["request_id"] == "req-uuid-1234"
    assert entry["input_tokens"] == 500
    assert entry["output_tokens"] == 150
    assert entry["total_prompt_tokens"] == 1500
    assert entry["billing_mode"] == "subscription_included"
    assert entry["billed_cost_usd"] == 0.0
    assert entry["estimated_api_equivalent_cost_usd"] > 0.0
    assert "Analyze the following" not in json.dumps(entry)


def test_2_successful_haiku_5_5_sync_and_async_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (0, _cli_result_json("causal inference, multilevel models", model=CLAUDE_HAIKU_5_5), "")
        ],
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    sync_resp = call_claude(
        prompt="Extract the keywords.",
        model="claude-haiku-5-5",
    )
    assert sync_resp == "causal inference, multilevel models"
    print_cmd = [c["cmd"] for c in harness.calls if "-p" in c["cmd"]][0]
    assert print_cmd[print_cmd.index("--model") + 1] == "claude-haiku-5-5"

    # Also verify async execution path (`asyncio.create_subprocess_exec`)
    async_calls: list[tuple[Any, ...]] = []

    async def _fake_async_exec(*args: Any, **kwargs: Any) -> Any:
        async_calls.append(args)

        class _AsyncProc:
            pid = 51515
            returncode = 0

            async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
                if "--version" in args:
                    return b"2.1.351 (Claude Code)\n", b""
                if len(args) >= 3 and args[1] == "auth" and args[2] == "status":
                    return _auth_json().encode("utf-8"), b""
                assert input == b"Extract async keywords."
                return (
                    _cli_result_json("async_haiku_keywords", model=CLAUDE_HAIKU_5_5).encode("utf-8"),
                    b"",
                )

            async def wait(self) -> int:
                return 0

        return _AsyncProc()

    monkeypatch.setattr("src.claude_cli_backend.asyncio.create_subprocess_exec", _fake_async_exec)
    async_resp = asyncio.run(
        call_claude_async(prompt="Extract async keywords.", model="claude-haiku-5-5")
    )
    assert async_resp == "async_haiku_keywords"
    assert any("-p" in c and "claude-haiku-5-5" in c for c in async_calls)


# ---------------------------------------------------------------------------
# 3 & 4. Multiline, Special Characters, Long System Prompt, & CJK/English Unicode
# ---------------------------------------------------------------------------


def test_3_multiline_prompt_special_chars_and_large_system_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[(0, _cli_result_json("MULTILINE_PARSED_OK", model=CLAUDE_SONNET_5_5), "")],
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    tricky_prompt = (
        "Line 1: Evaluate $\\hat{\\tau}_{DR} = \\frac{1}{n}\\sum_{i=1}^n \\psi_i$\n"
        "Line 2: Shell chars $(whoami) `uname -a` \"double\" 'single' | grep foo; rm -rf /\n"
        "Line 3: Trailing backslash \\\n"
    )
    large_sys_prompt = "You are a methodological proof checker.\n" + ("Rule: verify bounds.\n" * 2000)
    assert len(large_sys_prompt.encode("utf-8")) > SYSTEM_PROMPT_FILE_THRESHOLD_BYTES

    out = call_claude(
        prompt=tricky_prompt,
        model=CLAUDE_SONNET_5_5,
        system_prompt=large_sys_prompt,
    )
    assert out == "MULTILINE_PARSED_OK"
    p_call = [c for c in harness.calls if "-p" in c["cmd"]][0]
    assert p_call["stdin_bytes"].decode("utf-8") == tricky_prompt
    assert "--system-prompt-file" in p_call["cmd"]
    assert p_call["system_prompt_file_content"] == large_sys_prompt


def test_4_chinese_and_english_unicode_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bilingual_answer = (
        "摘要分析 (Abstract Summary): 双重稳健估计量 (Doubly Robust Estimator) 在样本量 N = 1,200 "
        "且存在聚类异质性 (ICC = 0.15) 时保持 95.1% 的经验覆盖率 (empirical coverage, α = 0.05)。"
    )
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[(0, _cli_result_json(bilingual_answer, model=CLAUDE_HAIKU_5_5), "")],
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    bilingual_prompt = (
        "请用中文和英文总结以下因果推断研究摘要：\n"
        "We evaluate cluster-robust doubly robust estimation under informative cluster sizes (n_g ∈ [15, 120])."
    )
    resp = call_claude(prompt=bilingual_prompt, model=CLAUDE_HAIKU_5_5)
    assert resp == bilingual_answer
    p_call = [c for c in harness.calls if "-p" in c["cmd"]][0]
    assert p_call["stdin_bytes"].decode("utf-8") == bilingual_prompt


# ---------------------------------------------------------------------------
# 5. Structured JSON Output & Schema Validation (Outer Envelope vs Inner JSON)
# ---------------------------------------------------------------------------


@dataclass
class _ExtractedKeywords:
    keywords: list[str]
    sample_size: int


class _PydanticLikeSummary:
    """Stub mimicking Pydantic v2 `model_json_schema()` and `model_validate()`."""

    def __init__(self, verdict: str, score: float) -> None:
        self.verdict = verdict
        self.score = score

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "verdict": {"type": "string"},
                "score": {"type": "number"},
            },
            "required": ["verdict", "score"],
        }

    @classmethod
    def model_validate(cls, data: Any) -> "_PydanticLikeSummary":
        if not isinstance(data, dict) or "verdict" not in data or "score" not in data:
            raise ValueError("Missing required fields verdict/score")
        if not isinstance(data["score"], (int, float)):
            raise ValueError("score must be numeric")
        return cls(verdict=str(data["verdict"]), score=float(data["score"]))

    def model_dump(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "score": self.score}


def test_5_structured_json_distinguishes_cli_envelope_from_inner_model_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Case A: Model returns fenced JSON inside `result` (including keys that overlap envelope names!)
    inner_fenced = '```json\n{"keywords": ["REML", "CR2"], "sample_size": 450}\n```'
    # Case B: CLI `--json-schema` populates `structured_output`
    structured_payload = {"verdict": "accept", "score": 8.4}
    # Case C: Invalid inner JSON failing Pydantic schema validation
    bad_payload = {"verdict": "accept", "score": "not-a-number"}

    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (0, _cli_result_json(inner_fenced, model=CLAUDE_HAIKU_5_5), ""),
            (
                0,
                _cli_result_json(
                    "",
                    model=CLAUDE_SONNET_5_5,
                    structured_output=structured_payload,
                ),
                "",
            ),
            (
                0,
                _cli_result_json(
                    json.dumps(bad_payload),
                    model=CLAUDE_SONNET_5_5,
                    structured_output=bad_payload,
                ),
                "",
            ),
        ],
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    parsed_dc = call_claude_json(
        "Extract keywords and sample size.",
        model=CLAUDE_HAIKU_5_5,
        response_model=_ExtractedKeywords,
    )
    assert isinstance(parsed_dc, _ExtractedKeywords)
    assert parsed_dc.keywords == ["REML", "CR2"]
    assert parsed_dc.sample_size == 450

    parsed_pyd = call_claude(
        "Score manuscript.",
        model=CLAUDE_SONNET_5_5,
        response_model=_PydanticLikeSummary,
    )
    assert isinstance(parsed_pyd, _PydanticLikeSummary)
    assert parsed_pyd.verdict == "accept"
    assert parsed_pyd.score == pytest.approx(8.4)
    second_print_cmd = [c["cmd"] for c in harness.calls if "-p" in c["cmd"]][1]
    assert "--json-schema" in second_print_cmd

    with pytest.raises(ClaudeMalformedResponseError, match="schema validation"):
        call_claude(
            "Score manuscript with bad output.",
            model=CLAUDE_SONNET_5_5,
            response_model=_PydanticLikeSummary,
        )


# ---------------------------------------------------------------------------
# 6, 7 & 8. Missing CLI, Invalid Auth, and Conflicting API Credentials
# ---------------------------------------------------------------------------


def test_6_missing_cli_installation_fails_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.delenv("CLAUDE_CLI_PATH", raising=False)
    monkeypatch.setattr("src.claude_cli_backend.shutil.which", lambda _: None)

    with pytest.raises(ClaudeCLINotFoundError, match="not installed or not on PATH"):
        call_claude("Test prompt", model=CLAUDE_SONNET_5_5)


def test_7_invalid_or_logged_out_authentication_never_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        auth_stdout=_auth_json(logged_in=False, auth_method="none", subscription_type=None),
        auth_rc=1,
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setenv("CLAUDE_CLI_MAX_RETRIES", "3")
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    with pytest.raises(ClaudeAuthenticationError, match="not logged in"):
        call_claude("Test prompt", model=CLAUDE_SONNET_5_5)

    # Zero `-p` generation calls were made and auth failure was NOT retried
    assert [c for c in harness.calls if "-p" in c["cmd"]] == []
    assert len([c for c in harness.calls if "auth" in c["cmd"]]) == 1


def test_8_conflicting_api_credentials_sanitized_and_rejected_in_auth_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Part A: Verify conflicting env vars are stripped from child process without mutating os.environ
    secret_val = "sk-ant-api03-FAKE_TEST_ONLY_NOT_A_REAL_KEY"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret_val)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "bearer-conflict-token")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example.invalid")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
    monkeypatch.setenv("CLAUDE_CODE_SIMPLE", "1")

    clean_env, stripped = build_sanitized_cli_env()
    for var in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "CLAUDE_CODE_SIMPLE",
    ):
        assert var not in clean_env
        assert var in stripped
    # Global os.environ must remain completely untouched
    assert os.environ["ANTHROPIC_API_KEY"] == secret_val

    harness_ok = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[(0, _cli_result_json("CLEAN_CHILD_ENV_OK", model=CLAUDE_HAIKU_5_5), "")],
    )
    log_path = tmp_path / "sanitized_audit.jsonl"
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness_ok.bin_path))
    monkeypatch.setenv("CLAUDE_CLI_LOG_PATH", str(log_path))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness_ok.popen_factory)

    assert call_claude("Check child env", model=CLAUDE_HAIKU_5_5) == "CLEAN_CHILD_ENV_OK"
    for call in harness_ok.calls:
        for conflict_key in CONFLICTING_CLI_ENV_VARS:
            assert conflict_key not in call["env"]
    # Ensure secret values never appear anywhere in logs
    log_raw = log_path.read_text(encoding="utf-8")
    assert secret_val not in log_raw
    assert "bearer-conflict-token" not in log_raw

    # Part B: Reject api_key, api_key_helper, third_party, and Console-only auth states
    bad_auth_cases = [
        _auth_json(logged_in=True, auth_method="api_key", subscription_type=None),
        _auth_json(logged_in=True, auth_method="api_key_helper", subscription_type="enterprise"),
        _auth_json(logged_in=True, auth_method="third_party", api_provider="bedrock", subscription_type=None),
        _auth_json(logged_in=True, auth_method="claude.ai", subscription_type=None),
    ]
    for bad_auth in bad_auth_cases:
        harness_bad = _FakeClaudeBinaryHarness(tmp_path, auth_stdout=bad_auth, auth_rc=0)
        monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness_bad.popen_factory)
        with pytest.raises(ClaudeConflictingCredentialsError):
            verify_claude_cli_ready(ClaudeBackendConfig(backend="cli", cli_path=str(harness_bad.bin_path)))


# ---------------------------------------------------------------------------
# 9, 10, 11 & 12. Quota Exhaustion, Timeout, Malformed Output, Model Unavailability
# ---------------------------------------------------------------------------


def test_9_subscription_quota_exhaustion_stops_immediately_without_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (
                0,
                _cli_result_json(
                    "You've hit your 5-hour limit. Your usage limit resets at 6:00 PM.",
                    model=CLAUDE_SONNET_5_5,
                    is_error=True,
                ),
                "",
            )
        ],
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setenv("CLAUDE_CLI_MAX_RETRIES", "3")
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    with pytest.raises(ClaudeSubscriptionQuotaError, match="quota exhausted"):
        call_claude("Draft methods section.", model=CLAUDE_SONNET_5_5)

    # Strictly 1 attempt (0 retries on exhausted subscription quota)
    assert len([c for c in harness.calls if "-p" in c["cmd"]]) == 1


def test_10_timeout_terminates_process_group_cleanly_without_blind_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _FakeClaudeBinaryHarness(tmp_path)
    harness.print_delay_sec = 2.0
    killed_signals: list[tuple[int, int]] = []

    def _fake_killpg(pid: int, sig: int) -> None:
        killed_signals.append((pid, sig))

    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setenv("CLAUDE_CLI_TIMEOUT", "0.05")
    monkeypatch.setenv("CLAUDE_CLI_MAX_RETRIES", "2")
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)
    monkeypatch.setattr("src.claude_cli_backend.os.killpg", _fake_killpg)

    with pytest.raises(ClaudeTimeoutError, match="timed out"):
        call_claude("Long running task", model=CLAUDE_SONNET_5_5)

    assert len([c for c in harness.calls if "-p" in c["cmd"]]) == 1
    assert len(killed_signals) >= 1


def test_11_malformed_and_empty_responses_handled_explicitly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (0, "NOT_JSON_AT_ALL <<<", ""),
            (0, json.dumps({"unexpected": "object_without_type_result"}), ""),
            (0, _cli_result_json("   ", model=CLAUDE_SONNET_5_5), ""),
            (0, _cli_result_json("Refused", model=CLAUDE_SONNET_5_5, stop_reason="refusal"), ""),
        ],
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    with pytest.raises(ClaudeMalformedResponseError):
        call_claude("Prompt 1", model=CLAUDE_SONNET_5_5)
    with pytest.raises(ClaudeMalformedResponseError):
        call_claude("Prompt 2", model=CLAUDE_SONNET_5_5)
    with pytest.raises(ClaudeEmptyResponseError):
        call_claude("Prompt 3", model=CLAUDE_SONNET_5_5)
    with pytest.raises(ClaudeEmptyResponseError, match="refusal"):
        call_claude("Prompt 4", model=CLAUDE_SONNET_5_5)


def test_12_model_unavailability_and_silent_substitution_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 12a: Unpinned alias rejected upfront
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    with pytest.raises(ClaudeModelUnavailableError, match="Unpinned model alias"):
        call_claude("Prompt", model="sonnet")

    # 12b: CLI reports model unavailable on plan -> ClaudeModelUnavailableError (0 retries)
    # 12c: CLI silently substitutes claude-haiku-5-5 when claude-sonnet-5-5 was requested -> rejected!
    # 12d: CLI reports dated snapshot claude-sonnet-5-5-20261001 -> accepted!
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (
                0,
                _cli_result_json(
                    "Model 'claude-sonnet-5-5' is not available on your current subscription plan.",
                    model=CLAUDE_SONNET_5_5,
                    is_error=True,
                    api_error_status=404,
                ),
                "",
            ),
            (
                0,
                _cli_result_json(
                    "Substituted answer",
                    model=CLAUDE_HAIKU_5_5,
                ),
                "",
            ),
            (
                0,
                _cli_result_json(
                    "Dated snapshot answer",
                    model="claude-sonnet-5-5-20261001",
                ),
                "",
            ),
        ],
    )
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setenv("CLAUDE_CLI_MAX_RETRIES", "2")
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    with pytest.raises(ClaudeModelUnavailableError, match="unavailable"):
        call_claude("Prompt A", model=CLAUDE_SONNET_5_5)

    with pytest.raises(ClaudeModelUnavailableError, match="Model substitution refused"):
        call_claude("Prompt B", model=CLAUDE_SONNET_5_5)

    detailed = call_claude_detailed("Prompt C", model=CLAUDE_SONNET_5_5)
    assert detailed.text == "Dated snapshot answer"
    assert detailed.metadata.requested_model == "claude-sonnet-5-5"
    assert detailed.metadata.actual_model == "claude-sonnet-5-5-20261001"


# ---------------------------------------------------------------------------
# 13, 14 & 15. No Paid Fallback, DeepSeek Preservation, & Backend Switching
# ---------------------------------------------------------------------------


def test_13_prevention_of_automatic_paid_api_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Even if CLAUDE_ALLOW_PAID_FALLBACK=true is set, policy refuses it immediately
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_ALLOW_PAID_FALLBACK", "true")
    with pytest.raises(ClaudePolicyError, match="prohibited"):
        ClaudeBackendConfig.from_env()
    monkeypatch.setenv("CLAUDE_ALLOW_PAID_FALLBACK", "false")

    # Even when ANTHROPIC_API_KEY and DEEPSEEK_API_KEY exist in os.environ, a CLI failure
    # must NEVER invoke paid anthropic.Anthropic or fall back to paid DeepSeek!
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-test-never-called")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-fake-test-never-called")

    anthropic_spy = MagicMock(side_effect=AssertionError("Paid Anthropic SDK must NOT be called!"))
    monkeypatch.setattr("anthropic.Anthropic", anthropic_spy)

    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (
                0,
                _cli_result_json("You've hit your usage limit.", model=CLAUDE_SONNET_5_5, is_error=True),
                "",
            )
        ],
    )
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    router = Phase2LLMRouter(
        config={
            "qmars": {
                "stages": {
                    "final_sonnet_cert": {
                        "provider": "anthropic",
                        "model": "claude-sonnet-5-5",
                        "effort": "low",
                        "max_tokens": 8192,
                    }
                }
            }
        },
        fallback_to_deepseek_on_anthropic_cap=True,
    )
    deepseek_spy = MagicMock(side_effect=AssertionError("Paid DeepSeek fallback must NOT run!"))
    monkeypatch.setattr(router, "_call_deepseek", deepseek_spy)

    with pytest.raises(ClaudeSubscriptionQuotaError):
        router.call("final_sonnet_cert", "System prompt", "Audit manuscript")

    anthropic_spy.assert_not_called()
    deepseek_spy.assert_not_called()


class _DummyPipelineAgent(BaseAgent):
    def run(self, **kwargs: Any) -> Any:
        return None


def test_14_preservation_of_existing_deepseek_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-unit-test-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    # 1. BaseAgent routed to DeepSeek uses OpenAI-compatible DeepSeek client untouched
    fake_openai_client = MagicMock()
    fake_openai_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="DEEPSEEK_AGENT_OK"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=200,
            completion_tokens=40,
            prompt_cache_hit_tokens=100,
        ),
    )
    fake_openai_client.chat.completions.create.return_value = fake_openai_resp
    monkeypatch.setattr("openai.OpenAI", lambda **kw: fake_openai_client)

    ctx = SimpleNamespace(
        dataset_name="hsls09_public",
        task_type="prediction",
        output_dir=str(tmp_path),
        revision_cycle=0,
        current_state="WRITING",
        log=[],
        errors=[],
        truncation_records=[],
    )
    cfg = {
        "llm_provider": "deepseek",
        "deepseek": {"models": {"writer": "deepseek-flash"}},
        "paths": {"agent_prompts": str(REPO_ROOT / "agent_prompts")},
    }
    agent = _DummyPipelineAgent(ctx, "writer", cfg, executor=MagicMock())
    agent.system_prompt = "DeepSeek system prompt"
    agent.skills = None
    assert agent._provider == "deepseek"
    assert agent.model == "deepseek-flash"
    assert agent.call_llm("Draft paragraph.") == "DEEPSEEK_AGENT_OK"
    ds_call_kwargs = fake_openai_client.chat.completions.create.call_args.kwargs
    assert ds_call_kwargs["model"] == "deepseek-flash"
    assert ds_call_kwargs["extra_body"] == {"thinking": {"type": "disabled"}}


def test_15_backend_switching_across_call_claude_router_and_base_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (0, _cli_result_json("CLI_CALL_OK", model=CLAUDE_SONNET_5_5, input_tokens=400, output_tokens=80), ""),
            (0, _cli_result_json("CLI_ROUTER_HAIKU_OK", model=CLAUDE_HAIKU_5_5, input_tokens=300, output_tokens=60), ""),
            (0, _cli_result_json("CLI_BASEAGENT_OK", model=CLAUDE_SONNET_5_5, input_tokens=500, output_tokens=100), ""),
        ],
    )
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    # Fake paid Anthropic SDK client for `CLAUDE_BACKEND=api`
    fake_api_msg = SimpleNamespace(
        id="msg_paid_api_01",
        model=CLAUDE_SONNET_5_5,
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="PAID_API_OK")],
        usage=SimpleNamespace(
            input_tokens=400,
            output_tokens=80,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )
    fake_stream = MagicMock()
    fake_stream.__enter__.return_value = fake_stream
    fake_stream.__exit__.return_value = False
    fake_stream.get_final_message.return_value = fake_api_msg
    fake_anthropic_instance = MagicMock()
    fake_anthropic_instance.messages.create.return_value = fake_api_msg
    fake_anthropic_instance.messages.stream.return_value = fake_stream
    monkeypatch.setattr("anthropic.Anthropic", lambda **kw: fake_anthropic_instance)

    # --- Mode 1: CLAUDE_BACKEND=cli (works even with NO ANTHROPIC_API_KEY set!) ---
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    assert resolve_claude_backend() == "cli"

    assert call_claude("Test direct CLI", model=CLAUDE_SONNET_5_5) == "CLI_CALL_OK"

    usage_jsonl = tmp_path / "unified_usage.jsonl"
    u_router = UnifiedLLMRouter(
        config={
            "qmars": {
                "stages": {
                    "micro_falsifier": {
                        "provider": "anthropic",
                        "model": "claude-haiku-5-5",
                        "effort": "low",
                        "max_tokens": 4096,
                    }
                }
            }
        },
        token_usage_jsonl_path=usage_jsonl,
    )
    r_cli = u_router.call("micro_falsifier", "Audit section", "Section text")
    assert r_cli.text == "CLI_ROUTER_HAIKU_OK"
    assert r_cli.backend == "cli"
    assert r_cli.billing_mode == "subscription_included"
    assert r_cli.cost_usd == 0.0
    assert (r_cli.estimated_api_equivalent_cost_usd or 0.0) > 0.0

    agent_dir = tmp_path / "agent_cli_run"
    agent_dir.mkdir()
    ctx = SimpleNamespace(
        dataset_name="hsls09_public",
        task_type="prediction",
        output_dir=str(agent_dir),
        revision_cycle=0,
        current_state="WRITING",
        log=[],
        errors=[],
        truncation_records=[],
    )
    agent_cfg = {
        "per_stage_providers": {
            "writer": {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "low"}
        },
        "paths": {"agent_prompts": str(REPO_ROOT / "agent_prompts")},
    }
    cli_agent = _DummyPipelineAgent(ctx, "writer", agent_cfg, executor=MagicMock())
    cli_agent.system_prompt = "Academic writer system prompt."
    cli_agent.skills = None
    assert cli_agent.call_llm("Write abstract.") == "CLI_BASEAGENT_OK"

    # Check src.cost distinguishes $0.00 billed spend from API-equivalent estimate
    usages = load_usage(str(agent_dir))
    assert len(usages) == 1
    pricing = load_pricing(root_config())
    assert cost_usd(usages[0], pricing) == 0.0
    summary = summarize(usages, pricing)
    assert summary.cost_usd == 0.0
    assert summary.subscription_cli_calls == 1
    assert summary.estimated_api_equivalent_cost_usd > 0.0
    fake_anthropic_instance.messages.create.assert_not_called()
    fake_anthropic_instance.messages.stream.assert_not_called()

    # --- Mode 2: Switch to CLAUDE_BACKEND=api ---
    monkeypatch.setenv("CLAUDE_BACKEND", "api")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-paid")
    assert resolve_claude_backend() == "api"

    paid_res = call_claude_detailed("Test paid API", model=CLAUDE_SONNET_5_5)
    assert paid_res.text == "PAID_API_OK"
    assert paid_res.metadata.backend == "api"
    assert paid_res.metadata.billing_mode == "paid_api"
    assert paid_res.metadata.billed_cost_usd > 0.0
    fake_anthropic_instance.messages.create.assert_called_once()

    api_agent = _DummyPipelineAgent(ctx, "writer", agent_cfg, executor=MagicMock())
    api_agent.system_prompt = "Academic writer system prompt."
    api_agent.skills = None
    assert api_agent.call_llm("Write abstract via paid API.") == "PAID_API_OK"
    fake_anthropic_instance.messages.stream.assert_called_once()


# ---------------------------------------------------------------------------
# Additional Reliability, Caching, Parameter Policy & Checkpointing Tests
# ---------------------------------------------------------------------------


def test_transient_overload_retries_with_backoff_and_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (
                1,
                _cli_result_json(
                    "529 Overloaded: Anthropic servers temporarily overloaded",
                    model=CLAUDE_HAIKU_5_5,
                    is_error=True,
                    api_error_status=529,
                ),
                "",
            ),
            (0, _cli_result_json("RECOVERED_AFTER_RETRY", model=CLAUDE_HAIKU_5_5), ""),
        ],
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setenv("CLAUDE_CLI_MAX_RETRIES", "2")
    monkeypatch.setenv("CLAUDE_CLI_RETRY_BASE_DELAY", "0.01")
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    res = call_claude_detailed("Retry test", model=CLAUDE_HAIKU_5_5)
    assert res.text == "RECOVERED_AFTER_RETRY"
    assert res.metadata.retry_count == 1
    assert len([c for c in harness.calls if "-p" in c["cmd"]]) == 2


def test_concurrency_semaphore_enforces_max_parallel_cli_processes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[(0, _cli_result_json("SERIALIZED_OK", model=CLAUDE_HAIKU_5_5), "")],
    )
    harness.print_delay_sec = 0.04
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setenv("CLAUDE_CLI_MAX_CONCURRENCY", "1")
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    results: list[str] = []
    errors: list[Exception] = []

    def _worker(i: int) -> None:
        try:
            results.append(call_claude(f"Concurrent prompt {i}", model=CLAUDE_HAIKU_5_5))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(idx,)) for idx in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(results) == 4
    assert harness.max_observed_concurrency == 1


def test_optional_sha256_cache_and_independent_replication_bypass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "resp_cache"
    harness = _FakeClaudeBinaryHarness(
        tmp_path,
        print_responses=[
            (0, _cli_result_json("GEN_1", model=CLAUDE_HAIKU_5_5), ""),
            (0, _cli_result_json("GEN_2_INDEPENDENT", model=CLAUDE_HAIKU_5_5), ""),
        ],
    )
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    monkeypatch.setenv("CLAUDE_CLI_PATH", str(harness.bin_path))
    monkeypatch.setenv("CLAUDE_CLI_CACHE_ENABLED", "true")
    monkeypatch.setenv("CLAUDE_CLI_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr("src.claude_cli_backend.subprocess.Popen", harness.popen_factory)

    # First call -> cache miss
    r1 = call_claude_detailed(
        "Sensitive research prompt text",
        model=CLAUDE_HAIKU_5_5,
        system_prompt="Sys v1",
        prompt_template_version="tpl-1.0",
    )
    assert r1.text == "GEN_1"
    assert r1.metadata.cache_status == "miss"

    # Verify sensitive prompt is NOT stored in plaintext inside cache files
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 1
    assert "Sensitive research prompt text" not in cache_files[0].read_text(encoding="utf-8")

    # Second identical call -> cache hit (0 additional `-p` subprocesses)
    r2 = call_claude_detailed(
        "Sensitive research prompt text",
        model=CLAUDE_HAIKU_5_5,
        system_prompt="Sys v1",
        prompt_template_version="tpl-1.0",
    )
    assert r2.text == "GEN_1"
    assert r2.metadata.cache_status == "hit"
    assert len([c for c in harness.calls if "-p" in c["cmd"]]) == 1

    # Independent stochastic replication -> bypasses cache!
    r3 = call_claude_detailed(
        "Sensitive research prompt text",
        model=CLAUDE_HAIKU_5_5,
        system_prompt="Sys v1",
        prompt_template_version="tpl-1.0",
        independent_replication=True,
    )
    assert r3.text == "GEN_2_INDEPENDENT"
    assert r3.metadata.cache_status == "bypassed_replication"
    assert len([c for c in harness.calls if "-p" in c["cmd"]]) == 2

    # Verify cache key sensitivity across all required inputs
    base_k = compute_claude_cache_key(
        backend="cli",
        model=CLAUDE_SONNET_5_5,
        prompt="p",
        system_prompt="s",
        effort="low",
        prompt_template_version="v1",
    )
    assert base_k != compute_claude_cache_key(
        backend="api", model=CLAUDE_SONNET_5_5, prompt="p", system_prompt="s", effort="low", prompt_template_version="v1"
    )
    assert base_k != compute_claude_cache_key(
        backend="cli", model=CLAUDE_HAIKU_5_5, prompt="p", system_prompt="s", effort="low", prompt_template_version="v1"
    )
    assert base_k != compute_claude_cache_key(
        backend="cli", model=CLAUDE_SONNET_5_5, prompt="p", system_prompt="s", effort="high", prompt_template_version="v1"
    )
    assert base_k != compute_claude_cache_key(
        backend="cli", model=CLAUDE_SONNET_5_5, prompt="p", system_prompt="s", effort="low", prompt_template_version="v2"
    )


def test_unsupported_parameters_rejected_explicitly_and_checkpoint_resumes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CLAUDE_BACKEND", "cli")
    for bad_kwargs in (
        {"temperature": 0.7},
        {"top_p": 0.9},
        {"top_k": 40},
        {"max_tokens": 1024},
        {"seed": 42},
        {"stop_sequences": ["STOP"]},
    ):
        with pytest.raises(UnsupportedClaudeParameterError):
            call_claude("Test param validation", model=CLAUDE_SONNET_5_5, **bad_kwargs)

    with pytest.raises(ClaudeBackendConfigError):
        resolve_claude_backend(backend="invalid_backend")

    # Resumable batch checkpoint preserves completed items across quota interruption
    ckpt_path = tmp_path / "batch_checkpoint.json"
    ckpt = ClaudeWorkflowCheckpoint(ckpt_path)
    ckpt.record_completed("abstract_01", "COMPLETED_RESULT_1")

    reloaded = ClaudeWorkflowCheckpoint(ckpt_path)
    assert reloaded.is_completed("abstract_01") is True
    assert reloaded.is_completed("abstract_02") is False
    assert (reloaded.get("abstract_01") or {})["text"] == "COMPLETED_RESULT_1"


def test_config_yaml_and_cli_routing_profile_load_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config import load_config

    monkeypatch.delenv("CLAUDE_BACKEND", raising=False)
    monkeypatch.setenv("LSAR_HOME", str(REPO_ROOT.parent / "LSAR-public"))

    root_cfg = load_config(str(REPO_ROOT / "config.yaml"))
    assert resolve_claude_backend(root_cfg) == "api"
    assert root_cfg["claude_cli"]["max_concurrency"] == 1
    assert root_cfg["claude_cli"]["allow_paid_fallback"] is False

    cli_profile_path = REPO_ROOT / "runs" / "v11_qmars_claude_cli_sonnet_haiku.yaml"
    router = UnifiedLLMRouter(profile_path=cli_profile_path, mock_caller=lambda *_: "{}")
    assert resolve_claude_backend(router.config) == "cli"
    for stage_name in (
        "query_planner",
        "gap_synthesizer",
        "protocol_drafter",
        "ademp_red_teamer",
        "sim_codegen",
        "manuscript_writer",
        "micro_falsifier",
        "final_sonnet_cert",
    ):
        rt = router.resolve_route(stage_name)
        assert rt.provider == "anthropic"
        assert rt.model in {CLAUDE_SONNET_5_5, CLAUDE_HAIKU_5_5}


def test_v11_empirical_cli_profile_ascii_and_sequential_review_gates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from qmars.cli import build_parser
    from src.config import load_config
    from src.research.empirical_review_gate import (
        EMPIRICAL_DIMENSIONS,
        score_empirical_study,
    )
    from src.research.llm_router import LLMCallResult
    from src.research.methods_review_gate import (
        METHODS_DIMENSIONS,
        score_methodological_study,
    )

    monkeypatch.delenv("CLAUDE_BACKEND", raising=False)
    monkeypatch.setenv("LSAR_HOME", str(REPO_ROOT.parent / "LSAR-public"))

    for yaml_name in (
        "v11_qmars_claude_cli_sonnet_haiku.yaml",
        "v11_empirical_claude_cli_sonnet_haiku.yaml",
        "v12_qmars_claude_cli_sonnet_haiku.yaml",
    ):
        yp = REPO_ROOT / "runs" / yaml_name
        raw_bytes = yp.read_bytes()
        assert all(b < 128 for b in raw_bytes), f"{yaml_name} must be pure 7-bit ASCII"

    emp_cfg = load_config(str(REPO_ROOT / "runs" / "v11_empirical_claude_cli_sonnet_haiku.yaml"))
    assert resolve_claude_backend(emp_cfg) == "cli"
    assert emp_cfg["claude_cli"]["max_concurrency"] == 1
    assert emp_cfg["claude_cli"]["allow_paid_fallback"] is False
    assert emp_cfg["v7"]["pdf_falsifier_repair"]["native_pdf"] is False
    for st_cfg in emp_cfg["per_stage_providers"].values():
        assert st_cfg["provider"] == "anthropic"
        assert st_cfg["model"] in {CLAUDE_SONNET_5_5, CLAUDE_HAIKU_5_5}

    # Verify qmars run-loop defaults to the active CLI subscription profile (V12/V11)
    parser = build_parser()
    rl_args = parser.parse_args(["run-loop", "--work-dir", str(tmp_path)])
    assert Path(rl_args.profile).name in {
        "v11_qmars_claude_cli_sonnet_haiku.yaml",
        "v12_qmars_claude_cli_sonnet_haiku.yaml",
    }

    # Verify both review gates run k_samples=3 SEQUENTIALLY (0 ThreadPoolExecutor calls)
    # when resolve_claude_backend(router.config) == "cli" and router.mock_caller is None.
    cli_router = UnifiedLLMRouter(
        profile_path=REPO_ROOT / "runs" / "v11_qmars_claude_cli_sonnet_haiku.yaml",
        mock_caller=None,
    )
    assert cli_router.mock_caller is None

    pool_boom = MagicMock(
        side_effect=AssertionError("ThreadPoolExecutor must NOT be used under CLAUDE_BACKEND=cli!")
    )
    monkeypatch.setattr("src.research.methods_review_gate.ThreadPoolExecutor", pool_boom)
    monkeypatch.setattr("src.research.empirical_review_gate.ThreadPoolExecutor", pool_boom)

    meth_calls: list[str] = []

    def _fake_call_json(stage: str, sys_p: str, usr_p: str) -> tuple[dict[str, Any], LLMCallResult]:
        meth_calls.append(usr_p)
        scores = {d: 7.8 for d in METHODS_DIMENSIONS}
        return (
            {"scores": scores, "summary": "Verified sequential CLI review."},
            LLMCallResult(
                stage=stage,
                provider="anthropic",
                model=CLAUDE_SONNET_5_5,
                text="{}",
                prompt_tokens=100,
                completion_tokens=20,
                cost_usd=0.0,
                backend="cli",
                billing_mode="subscription_included",
            ),
        )

    monkeypatch.setattr(cli_router, "call_json", _fake_call_json)

    meth_dir = tmp_path / "meth_study"
    meth_dir.mkdir()
    (meth_dir / "paper.tex").write_text("Clean methodological draft.", encoding="utf-8")
    m_res = score_methodological_study(meth_dir, router=cli_router, certify_sonnet=True, n_reviews=3)
    assert len(meth_calls) == 3
    assert len(m_res.individual_reviews) == 3
    pool_boom.assert_not_called()

    emp_calls: list[str] = []

    def _fake_call(stage: str, sys_p: str, usr_p: str) -> LLMCallResult:
        emp_calls.append(usr_p)
        scores = {d: 7.6 for d in EMPIRICAL_DIMENSIONS}
        return LLMCallResult(
            stage=stage,
            provider="anthropic",
            model=CLAUDE_SONNET_5_5,
            text=json.dumps({"scores": scores}),
            prompt_tokens=100,
            completion_tokens=20,
            cost_usd=0.0,
            backend="cli",
            billing_mode="subscription_included",
        )

    monkeypatch.setattr(cli_router, "call", _fake_call)

    emp_dir = tmp_path / "emp_study"
    emp_dir.mkdir()
    (emp_dir / "research_spec.json").write_text(json.dumps({"task_type": "causal_soo"}), encoding="utf-8")
    (emp_dir / "paper.tex").write_text("Clean empirical draft.", encoding="utf-8")
    e_res = score_empirical_study(emp_dir, router=cli_router, n_reviews=3)
    assert len(emp_calls) == 3
    assert len(e_res.individual_reviews) == 3
    assert e_res.passed is True
    pool_boom.assert_not_called()


