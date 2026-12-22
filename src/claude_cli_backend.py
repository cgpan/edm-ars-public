"""Subscription-based Claude Code CLI backend and unified Claude dispatch layer.

Implements an official, policy-compliant non-interactive Claude Code CLI backend
(``claude -p``) alongside the existing paid Anthropic Messages API backend for
personal, local research workflows.

Compliance & security invariants:
- Invokes only the official, unmodified ``claude`` CLI binary with ``shell=False``.
- Verifies subscription OAuth login solely via ``claude auth status``; never reads,
  extracts, copies, stores, logs, or forwards OAuth/session tokens or API keys.
- Strips conflicting paid-API, gateway, and third-party cloud provider environment
  variables from child CLI subprocesses without mutating ``os.environ``.
- Never uses ``--bare`` (which disables subscription OAuth authentication) and
  never uses ``--dangerously-skip-permissions`` or ``--fallback-model``.
- Isolates each CLI invocation in a fresh temporary working directory with built-in
  tools, MCP servers, slash commands, project settings, and session persistence
  disabled so independent text-generation requests stay independent.
- Never falls back automatically to the paid Anthropic API under any circumstances.
- Distinguishes client-side API-equivalent token cost estimates from actual billed
  USD (``billed_cost_usd = 0.0`` for subscription-included CLI calls).
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import random
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

logger = logging.getLogger("edmars.claude_cli_backend")

CLAUDE_SONNET_5_6 = "claude-sonnet-5-6"
CLAUDE_SONNET_5_5 = "claude-sonnet-5-5"
CLAUDE_HAIKU_5_5 = "claude-haiku-5-5"

SUPPORTED_BACKENDS: frozenset[str] = frozenset({"api", "cli"})
VALID_EFFORT_LEVELS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh", "max"})

#: Unpinned CLI aliases rejected to enforce exact model reproducibility.
UNPINNED_MODEL_ALIASES: frozenset[str] = frozenset(
    {
        "default",
        "best",
        "sonnet",
        "haiku",
        "opus",
        "fable",
        "opusplan",
        "sonnet[1m]",
        "opus[1m]",
    }
)

#: Minimum Claude Code version documented for Claude Sonnet/Haiku 5.5 support.
MIN_CLAUDE_5_5_VERSION: tuple[int, int, int] = (2, 1, 284)

#: Official Claude Code piped-stdin ceiling (10 MiB, per code.claude.com/docs/en/headless).
MAX_CLI_STDIN_BYTES: int = 10 * 1024 * 1024

#: Threshold above which system prompts are written to a temporary file inside
#: the isolated working directory and passed via --system-prompt-file to avoid OS ARG_MAX limits.
SYSTEM_PROMPT_FILE_THRESHOLD_BYTES: int = 32 * 1024

#: Environment variables that take precedence over Claude subscription OAuth login
#: or silently alter model/endpoint routing (per code.claude.com/docs/en/authentication).
CONFLICTING_CLI_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_PROFILE",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_SKIP_BEDROCK_AUTH",
    "CLAUDE_CODE_SKIP_VERTEX_AUTH",
    "CLAUDE_CODE_SKIP_FOUNDRY_AUTH",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_SIMPLE",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_FABLE_MODEL",
)

#: Claude 4.7+ and 5.x models omit sampling temperature on the Messages API.
_CLAUDE_OMIT_TEMP_RE = re.compile(r"^claude-[a-z]+-(?:4-[789]|5)(?:$|[-.])", re.IGNORECASE)

_SECRET_REDACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)\S+"),
    re.compile(r"(?i)(x-api-key\s*[:=]\s*)\S+"),
    re.compile(r"(?i)(anthropic_api_key\s*=\s*)\S+"),
    re.compile(r"(?i)(anthropic_auth_token\s*=\s*)\S+"),
    re.compile(r"(?i)(claude_code_oauth_token\s*=\s*)\S+"),
)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Typed Exception Hierarchy
# ---------------------------------------------------------------------------


class ClaudeBackendError(RuntimeError):
    """Base error for Claude backend failures."""

    error_category: str = "backend_error"
    retryable: bool = False


class ClaudeBackendConfigError(ClaudeBackendError, ValueError):
    """Invalid backend selection or configuration value."""

    error_category = "invalid_config"


class ClaudePolicyError(ClaudeBackendError):
    """Violation of subscription billing or compliance safeguards."""

    error_category = "policy_violation"


class UnsupportedClaudeParameterError(ClaudeBackendError, ValueError):
    """Unsupported generation parameter or multimodal input for the active backend."""

    error_category = "unsupported_parameter"


class ClaudeCLINotFoundError(ClaudeBackendError):
    """Official Claude Code CLI binary is not installed or not executable."""

    error_category = "missing_cli"


class ClaudeCLIVersionError(ClaudeBackendError):
    """Claude Code CLI version check failed or version is incompatible."""

    error_category = "invalid_version"


class ClaudeAuthenticationError(ClaudeBackendError):
    """Claude Code CLI is not authenticated with a valid Claude subscription."""

    error_category = "auth_failure"


class ClaudeConflictingCredentialsError(ClaudeAuthenticationError):
    """API-key, apiKeyHelper, Console-only, or third-party provider auth detected."""

    error_category = "conflicting_credentials"


class ClaudeSubscriptionQuotaError(ClaudeBackendError):
    """Claude subscription usage limit or plan quota is exhausted."""

    error_category = "quota_exhausted"


class ClaudeModelUnavailableError(ClaudeBackendError):
    """Requested model is unavailable under the active subscription or was substituted."""

    error_category = "model_unavailable"


class ClaudeTimeoutError(ClaudeBackendError):
    """Claude CLI subprocess exceeded configured timeout and was terminated."""

    error_category = "timeout"


class ClaudeMalformedResponseError(ClaudeBackendError):
    """CLI JSON envelope or model structured JSON output was malformed or failed validation."""

    error_category = "malformed_response"


class ClaudeEmptyResponseError(ClaudeBackendError):
    """Model returned an empty/whitespace-only response or refusal."""

    error_category = "empty_response"


class ClaudeTransientError(ClaudeBackendError):
    """Transient network, overload (529), or upstream 5xx error eligible for bounded retry."""

    error_category = "transient_error"
    retryable = True


class ClaudeSubprocessError(ClaudeBackendError):
    """Non-zero CLI subprocess exit or execution failure."""

    error_category = "subprocess_error"


# ---------------------------------------------------------------------------
# Helpers: Secret Redaction, Parsing, & Pricing Reference
# ---------------------------------------------------------------------------


def redact_secrets(text: str | None) -> str:
    """Scrub potential credential or bearer token substrings from diagnostic text."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = _SECRET_REDACTION_PATTERNS[0].sub("sk-ant-[REDACTED]", cleaned)
    for pat in _SECRET_REDACTION_PATTERNS[1:]:
        cleaned = pat.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def _parse_bool_env(raw: str | None, *, default: bool = False) -> bool:
    if raw is None or not str(raw).strip():
        return default
    norm = str(raw).strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ClaudeBackendConfigError(f"Invalid boolean configuration value: {raw!r}")


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def resolve_claude_backend(
    config: Mapping[str, Any] | None = None,
    *,
    backend: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> Literal["api", "cli"]:
    """Resolve the active Claude backend ('api' or 'cli').

    Precedence:
      1. Explicit ``backend`` argument
      2. ``CLAUDE_BACKEND`` environment variable
      3. ``config['claude_backend']`` or ``config['anthropic']['backend']``
      4. Default ``'api'`` (preserves existing behavior unless opted into ``'cli'``)
    """
    env = os.environ if environ is None else environ
    raw: Any = backend
    if raw is None or str(raw).strip() == "":
        raw = env.get("CLAUDE_BACKEND")
    if (raw is None or str(raw).strip() == "") and isinstance(config, Mapping):
        raw = config.get("claude_backend")
        if raw is None and isinstance(config.get("anthropic"), Mapping):
            raw = config["anthropic"].get("backend")
        if raw is None and isinstance(config.get("qmars"), Mapping):
            raw = config["qmars"].get("claude_backend")
    resolved = str(raw if (raw is not None and str(raw).strip() != "") else "api").strip().lower()
    if resolved not in SUPPORTED_BACKENDS:
        raise ClaudeBackendConfigError(
            f"Unsupported CLAUDE_BACKEND={resolved!r}. Supported values: 'cli', 'api'."
        )
    return "cli" if resolved == "cli" else "api"


def build_sanitized_cli_env(
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Return a sanitized child environment copy with conflicting API/cloud vars removed.

    Never mutates ``os.environ`` and returns only the names (never values) of
    stripped variables.
    """
    source = os.environ if environ is None else environ
    child_env = dict(source)
    stripped: list[str] = []
    for key in CONFLICTING_CLI_ENV_VARS:
        if key in child_env:
            val = child_env.pop(key)
            if str(val).strip():
                stripped.append(key)
    stripped.sort()
    return child_env, stripped


def parse_semver_tuple(version_str: str) -> tuple[int, int, int] | None:
    """Extract ``(major, minor, patch)`` from ``claude --version`` output."""
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", version_str or "")
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def validate_exact_model_id(model: str) -> str:
    """Ensure an exact, reproducible Claude model ID is requested (never a floating alias)."""
    cleaned = str(model or "").strip()
    if not cleaned:
        raise ClaudeModelUnavailableError("Model identifier must be a non-empty string.")
    if cleaned.lower() in UNPINNED_MODEL_ALIASES:
        raise ClaudeModelUnavailableError(
            f"Unpinned model alias {cleaned!r} is not permitted for reproducible research runs. "
            f"Specify an exact model identifier such as {CLAUDE_SONNET_5_5!r} or {CLAUDE_HAIKU_5_5!r}."
        )
    return cleaned


def _models_compatible(requested_model: str, reported_model: str) -> bool:
    """True when ``reported_model`` is ``requested_model`` or a dated snapshot of it."""
    req = requested_model.strip().lower()
    rep = reported_model.strip().lower()
    if not rep or rep == req:
        return True
    # Permit exact dated release suffixes such as claude-sonnet-5-5-20261001
    if rep.startswith(req + "-"):
        suffix = rep[len(req) + 1 :]
        if re.fullmatch(r"\d{8}(?:[-:@].+)?", suffix):
            return True
    return False


# ---------------------------------------------------------------------------
# Configuration, Auth Status, Metadata & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaudeBackendConfig:
    """Runtime configuration for Claude CLI and API backends."""

    backend: Literal["api", "cli"] = "api"
    cli_path: str | None = None
    max_concurrency: int = 1
    timeout_sec: float = 300.0
    max_retries: int = 2
    retry_base_delay_sec: float = 2.0
    cache_enabled: bool = False
    cache_dir: Path = Path(".cache/claude_cli_responses")
    allow_paid_fallback: bool = False
    log_path: Path | None = None
    unsupported_param_policy: Literal["error", "warn"] = "error"

    def __post_init__(self) -> None:
        if self.backend not in SUPPORTED_BACKENDS:
            raise ClaudeBackendConfigError(
                f"Unsupported backend {self.backend!r}; expected 'cli' or 'api'."
            )
        if self.allow_paid_fallback:
            raise ClaudePolicyError(
                "Automatic fallback to the paid Anthropic API (CLAUDE_ALLOW_PAID_FALLBACK=true) "
                "is prohibited to prevent accidental paid API charges. Select CLAUDE_BACKEND=api "
                "explicitly when paid API billing is intended."
            )
        if int(self.max_concurrency) < 1:
            raise ClaudeBackendConfigError(
                f"CLAUDE_CLI_MAX_CONCURRENCY must be >= 1, got {self.max_concurrency!r}."
            )
        if float(self.timeout_sec) <= 0:
            raise ClaudeBackendConfigError(
                f"CLAUDE_CLI_TIMEOUT must be > 0, got {self.timeout_sec!r}."
            )
        if int(self.max_retries) < 0:
            raise ClaudeBackendConfigError(
                f"CLAUDE_CLI_MAX_RETRIES must be >= 0, got {self.max_retries!r}."
            )
        if self.unsupported_param_policy not in {"error", "warn"}:
            raise ClaudeBackendConfigError(
                f"unsupported_param_policy must be 'error' or 'warn', got {self.unsupported_param_policy!r}."
            )

    @classmethod
    def from_env(
        cls,
        config: Mapping[str, Any] | None = None,
        *,
        backend: str | None = None,
        environ: Mapping[str, str] | None = None,
        unsupported_param_policy: Literal["error", "warn"] = "error",
        log_path: str | Path | None = None,
    ) -> "ClaudeBackendConfig":
        env = os.environ if environ is None else environ
        cli_cfg: Mapping[str, Any] = {}
        if isinstance(config, Mapping):
            if isinstance(config.get("claude_cli"), Mapping):
                cli_cfg = config["claude_cli"]
            elif isinstance(config.get("anthropic"), Mapping) and isinstance(
                config["anthropic"].get("cli"), Mapping
            ):
                cli_cfg = config["anthropic"]["cli"]

        resolved_backend = resolve_claude_backend(config, backend=backend, environ=env)
        cli_path = (
            env.get("CLAUDE_CLI_PATH")
            or (str(cli_cfg.get("cli_path")) if cli_cfg.get("cli_path") else None)
        )
        if cli_path is not None:
            cli_path = cli_path.strip() or None

        def _int_val(env_key: str, cfg_key: str, default: int) -> int:
            raw_v = env.get(env_key)
            if raw_v is None or not str(raw_v).strip():
                raw_v = cli_cfg.get(cfg_key, default)
            try:
                return int(raw_v)
            except (TypeError, ValueError) as exc:
                raise ClaudeBackendConfigError(
                    f"Invalid integer for {env_key}: {raw_v!r}"
                ) from exc

        def _float_val(env_key: str, cfg_key: str, default: float) -> float:
            raw_v = env.get(env_key)
            if raw_v is None or not str(raw_v).strip():
                raw_v = cli_cfg.get(cfg_key, default)
            try:
                return float(raw_v)
            except (TypeError, ValueError) as exc:
                raise ClaudeBackendConfigError(
                    f"Invalid number for {env_key}: {raw_v!r}"
                ) from exc

        max_conc = _int_val("CLAUDE_CLI_MAX_CONCURRENCY", "max_concurrency", 1)
        timeout_s = _float_val("CLAUDE_CLI_TIMEOUT", "timeout_sec", 300.0)
        max_ret = _int_val("CLAUDE_CLI_MAX_RETRIES", "max_retries", 2)
        base_delay = _float_val("CLAUDE_CLI_RETRY_BASE_DELAY", "retry_base_delay_sec", 2.0)

        raw_cache = env.get("CLAUDE_CLI_CACHE_ENABLED")
        if raw_cache is not None and str(raw_cache).strip():
            cache_enabled = _parse_bool_env(raw_cache, default=False)
        else:
            cache_enabled = bool(cli_cfg.get("cache_enabled", False))

        raw_fb = env.get("CLAUDE_ALLOW_PAID_FALLBACK")
        if raw_fb is not None and str(raw_fb).strip():
            allow_fb = _parse_bool_env(raw_fb, default=False)
        else:
            allow_fb = bool(cli_cfg.get("allow_paid_fallback", False))

        cache_dir_raw = (
            env.get("CLAUDE_CLI_CACHE_DIR")
            or cli_cfg.get("cache_dir")
            or ".cache/claude_cli_responses"
        )
        resolved_log_raw = log_path or env.get("CLAUDE_CLI_LOG_PATH") or cli_cfg.get("log_path")
        resolved_log = Path(str(resolved_log_raw)) if resolved_log_raw else None

        return cls(
            backend=resolved_backend,
            cli_path=cli_path,
            max_concurrency=max_conc,
            timeout_sec=timeout_s,
            max_retries=max_ret,
            retry_base_delay_sec=base_delay,
            cache_enabled=cache_enabled,
            cache_dir=Path(str(cache_dir_raw)),
            allow_paid_fallback=allow_fb,
            log_path=resolved_log,
            unsupported_param_policy=unsupported_param_policy,
        )


@dataclass(frozen=True)
class ClaudeCLIPreflightInfo:
    """Non-sensitive verified installation and subscription auth metadata."""

    cli_path: str
    claude_code_version: str
    logged_in: bool
    auth_method: str
    api_provider: str
    subscription_type: str
    login_expires_at: str | None = None
    stripped_env_vars: tuple[str, ...] = ()


@dataclass
class ClaudeCallMetadata:
    """Reproducibility and billing metadata recorded for every Claude invocation.

    Never stores credentials, tokens, or prompt/response text.
    """

    timestamp: str
    backend: Literal["api", "cli"]
    requested_model: str
    actual_model: str | None = None
    claude_code_version: str | None = None
    request_id: str | None = None
    session_id: str | None = None
    duration_sec: float = 0.0
    api_duration_sec: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    total_prompt_tokens: int = 0
    cache_status: Literal["disabled", "miss", "hit", "bypassed_replication"] = "disabled"
    retry_count: int = 0
    success: bool = False
    error_category: str | None = None
    stop_reason: str | None = None
    billing_mode: Literal["subscription_included", "paid_api"] = "subscription_included"
    billed_cost_usd: float = 0.0
    estimated_api_equivalent_cost_usd: float = 0.0
    cli_reported_cost_estimate_usd: float | None = None
    stripped_env_vars: list[str] = field(default_factory=list)
    ignored_parameters: list[str] = field(default_factory=list)
    prompt_template_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["duration_sec"] = round(float(self.duration_sec), 4)
        if self.api_duration_sec is not None:
            payload["api_duration_sec"] = round(float(self.api_duration_sec), 4)
        payload["billed_cost_usd"] = round(float(self.billed_cost_usd), 6)
        payload["estimated_api_equivalent_cost_usd"] = round(
            float(self.estimated_api_equivalent_cost_usd), 6
        )
        if self.cli_reported_cost_estimate_usd is not None:
            payload["cli_reported_cost_estimate_usd"] = round(
                float(self.cli_reported_cost_estimate_usd), 6
            )
        return payload


@dataclass(frozen=True)
class ClaudeCallResult:
    """Normalized response returned by ``call_claude_detailed`` across CLI and API."""

    text: str
    metadata: ClaudeCallMetadata
    structured_output: Any = None

    @property
    def model(self) -> str:
        return self.metadata.actual_model or self.metadata.requested_model

    @property
    def stop_reason(self) -> str | None:
        return self.metadata.stop_reason


# ---------------------------------------------------------------------------
# Concurrency Gate (Process-Wide Thread + Async Semaphore Manager)
# ---------------------------------------------------------------------------


class _ConcurrencyLimiterRegistry:
    """Manages conservative thread-safe concurrency gates keyed by max_concurrency."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._semaphores: dict[int, threading.BoundedSemaphore] = {}

    def get_thread_semaphore(self, max_concurrency: int) -> threading.BoundedSemaphore:
        limit = max(1, int(max_concurrency))
        with self._lock:
            sem = self._semaphores.get(limit)
            if sem is None:
                sem = threading.BoundedSemaphore(limit)
                self._semaphores[limit] = sem
            return sem


_CONCURRENCY_REGISTRY = _ConcurrencyLimiterRegistry()


# ---------------------------------------------------------------------------
# SHA-256 Local Response Cache (Opt-In, Disabled by Default)
# ---------------------------------------------------------------------------


def compute_claude_cache_key(
    *,
    backend: str,
    model: str,
    prompt: str,
    system_prompt: str = "",
    effort: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
    prompt_template_version: str = "",
    extra_settings: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 cache key over all generation inputs.

    Does not include credentials and ensures distinct keys across models,
    backends, prompts, system prompts, settings, and prompt-template versions.
    """
    canonical = {
        "schema": "claude-response-cache/v1",
        "backend": str(backend).strip().lower(),
        "model": str(model).strip(),
        "prompt": prompt,
        "system_prompt": system_prompt or "",
        "settings": {
            "effort": effort,
            "json_schema": dict(json_schema) if json_schema is not None else None,
            **(dict(extra_settings) if extra_settings else {}),
        },
        "prompt_template_version": str(prompt_template_version or ""),
    }
    encoded = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class ClaudeResponseCache:
    """Privacy-preserving local SHA-256 response cache (stores no plaintext prompts)."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("cache_key") == key and isinstance(
                data.get("text"), str
            ):
                return data
        except (OSError, ValueError):
            return None
        return None

    def put(self, key: str, *, text: str, structured_output: Any, metadata: ClaudeCallMetadata) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.cache_dir, 0o700)
            except OSError:
                pass
            payload = {
                "schema": "claude-response-cache-entry/v1",
                "cache_key": key,
                "stored_at": _utc_now_iso(),
                "backend": metadata.backend,
                "requested_model": metadata.requested_model,
                "actual_model": metadata.actual_model,
                "claude_code_version": metadata.claude_code_version,
                "stop_reason": metadata.stop_reason,
                "text": text,
                "structured_output": structured_output,
            }
            tmp_path = self.cache_dir / f".{key}.{uuid.uuid4().hex}.tmp"
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, self._entry_path(key))
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Resumable Batch Checkpoint Helper
# ---------------------------------------------------------------------------


class ClaudeWorkflowCheckpoint:
    """Atomic JSON checkpoint store preserving completed Claude results across interruptions."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("completed"), dict):
                self._items = {
                    str(k): dict(v)
                    for k, v in raw["completed"].items()
                    if isinstance(v, Mapping)
                }
        except (OSError, ValueError):
            self._items = {}

    def is_completed(self, item_id: str) -> bool:
        with self._lock:
            return str(item_id) in self._items

    def get(self, item_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._items.get(str(item_id))
            return dict(rec) if rec is not None else None

    def record_completed(
        self,
        item_id: str,
        result: ClaudeCallResult | str,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        with self._lock:
            if isinstance(result, ClaudeCallResult):
                entry: dict[str, Any] = {
                    "text": result.text,
                    "structured_output": result.structured_output,
                    "metadata": result.metadata.to_dict(),
                }
            else:
                entry = {"text": str(result), "saved_at": _utc_now_iso()}
            if extra:
                entry.update(dict(extra))
            self._items[str(item_id)] = entry
            self._flush_locked()

    def completed_ids(self) -> list[str]:
        with self._lock:
            return list(self._items.keys())

    def _flush_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.parent / f".{self.path.name}.{uuid.uuid4().hex}.tmp"
        payload = {
            "schema": "claude-workflow-checkpoint/v1",
            "updated_at": _utc_now_iso(),
            "n_completed": len(self._items),
            "completed": self._items,
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------------
# Metadata Audit Logging & Cost Estimation
# ---------------------------------------------------------------------------


def _estimate_api_equivalent_usd(
    model: str,
    *,
    total_prompt_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
) -> float:
    """Compute API-equivalent token cost estimate (NEVER treated as subscription billing)."""
    try:
        from src.research.llm_router import estimate_cost_usd

        return float(
            estimate_cost_usd(
                model,
                total_prompt_tokens,
                output_tokens,
                cached_tokens=cache_read_tokens,
                cache_creation_tokens=cache_creation_tokens,
            )
        )
    except Exception:  # noqa: BLE001
        return 0.0


_LOG_WRITE_LOCK = threading.Lock()


def _emit_call_metadata(metadata: ClaudeCallMetadata, log_path: Path | None) -> None:
    rec = metadata.to_dict()
    logger.info(
        "Claude call: backend=%s model=%s actual_model=%s success=%s duration=%.2fs "
        "in_tok=%d out_tok=%d cache=%s retries=%d billing=%s billed_usd=%.6f est_api_equiv_usd=%.6f err=%s",
        metadata.backend,
        metadata.requested_model,
        metadata.actual_model or metadata.requested_model,
        metadata.success,
        metadata.duration_sec,
        metadata.total_prompt_tokens,
        metadata.output_tokens,
        metadata.cache_status,
        metadata.retry_count,
        metadata.billing_mode,
        metadata.billed_cost_usd,
        metadata.estimated_api_equivalent_cost_usd,
        metadata.error_category or "none",
    )
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n"
        with _LOG_WRITE_LOCK:
            is_new = not log_path.exists()
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            if is_new:
                try:
                    os.chmod(log_path, 0o600)
                except OSError:
                    pass
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Subprocess Execution, Termination & Preflight Verification
# ---------------------------------------------------------------------------


def _terminate_popen_cleanly(proc: subprocess.Popen[bytes], *, grace_sec: float = 3.0) -> None:
    """Terminate a timed-out CLI process group via SIGTERM -> grace wait -> SIGKILL."""
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            proc.terminate()
    else:
        proc.terminate()
    try:
        proc.wait(timeout=grace_sec)
        return
    except subprocess.TimeoutExpired:
        pass
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            proc.kill()
    else:
        proc.kill()
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


async def _terminate_async_proc_cleanly(
    proc: asyncio.subprocess.Process, *, grace_sec: float = 3.0
) -> None:
    """Terminate a timed-out async CLI process group via SIGTERM -> grace wait -> SIGKILL."""
    if proc.returncode is not None:
        return
    if os.name == "posix" and proc.pid:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            proc.terminate()
    else:
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=grace_sec)
        return
    except TimeoutError:
        pass
    if os.name == "posix" and proc.pid:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            proc.kill()
    else:
        proc.kill()
    try:
        await asyncio.wait_for(proc.wait(), timeout=2.0)
    except TimeoutError:
        pass


def _run_cli_subprocess_sync(
    cmd: list[str],
    *,
    stdin_bytes: bytes | None,
    env: Mapping[str, str],
    cwd: str,
    timeout_sec: float,
) -> tuple[int, str, str]:
    """Run ``cmd`` synchronously with ``shell=False`` and clean process-group timeout cleanup."""
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "cwd": cwd,
        "env": dict(env),
        "shell": False,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except FileNotFoundError as exc:
        raise ClaudeCLINotFoundError(
            f"Official Claude Code CLI binary not found at {cmd[0]!r}. "
            "Install Claude Code (https://code.claude.com/docs/en/quickstart) and ensure "
            "'claude' is on PATH or set CLAUDE_CLI_PATH."
        ) from exc
    except PermissionError as exc:
        raise ClaudeCLINotFoundError(
            f"Claude Code CLI binary at {cmd[0]!r} is not executable: {exc}"
        ) from exc

    try:
        out_b, err_b = proc.communicate(input=stdin_bytes, timeout=timeout_sec)
    except subprocess.TimeoutExpired as exc:
        _terminate_popen_cleanly(proc)
        try:
            proc.communicate(timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        raise ClaudeTimeoutError(
            f"Claude CLI subprocess timed out after {timeout_sec:.1f}s and was terminated cleanly."
        ) from exc

    stdout = (out_b or b"").decode("utf-8", errors="replace")
    stderr = (err_b or b"").decode("utf-8", errors="replace")
    return int(proc.returncode or 0), stdout, stderr


async def _run_cli_subprocess_async(
    cmd: list[str],
    *,
    stdin_bytes: bytes | None,
    env: Mapping[str, str],
    cwd: str,
    timeout_sec: float,
) -> tuple[int, str, str]:
    """Run ``cmd`` asynchronously via ``asyncio.create_subprocess_exec`` (never shell)."""
    exec_kwargs: dict[str, Any] = {
        "stdin": asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "cwd": cwd,
        "env": dict(env),
    }
    if os.name == "posix":
        exec_kwargs["start_new_session"] = True
    try:
        proc = await asyncio.create_subprocess_exec(*cmd, **exec_kwargs)
    except FileNotFoundError as exc:
        raise ClaudeCLINotFoundError(
            f"Official Claude Code CLI binary not found at {cmd[0]!r}. "
            "Install Claude Code and ensure 'claude' is on PATH or set CLAUDE_CLI_PATH."
        ) from exc
    except PermissionError as exc:
        raise ClaudeCLINotFoundError(
            f"Claude Code CLI binary at {cmd[0]!r} is not executable: {exc}"
        ) from exc

    try:
        out_b, err_b = await asyncio.wait_for(
            proc.communicate(input=stdin_bytes),
            timeout=timeout_sec,
        )
    except TimeoutError as exc:
        await _terminate_async_proc_cleanly(proc)
        raise ClaudeTimeoutError(
            f"Claude CLI async subprocess timed out after {timeout_sec:.1f}s and was terminated cleanly."
        ) from exc

    stdout = (out_b or b"").decode("utf-8", errors="replace")
    stderr = (err_b or b"").decode("utf-8", errors="replace")
    return int(proc.returncode or 0), stdout, stderr


def resolve_claude_cli_binary(cli_path: str | None = None) -> str:
    """Locate and verify the official ``claude`` executable without running it."""
    candidate = (cli_path or "").strip() or shutil.which("claude")
    if not candidate:
        raise ClaudeCLINotFoundError(
            "Official Claude Code CLI ('claude') is not installed or not on PATH. "
            "Install it via 'curl -fsSL https://claude.ai/install.sh | bash' (or set CLAUDE_CLI_PATH) "
            "and authenticate with 'claude auth login'."
        )
    resolved = str(Path(candidate).expanduser())
    if not os.path.isfile(resolved) or not os.access(resolved, os.X_OK):
        raise ClaudeCLINotFoundError(
            f"Claude Code CLI binary at {resolved!r} does not exist or is not executable."
        )
    return resolved


def validate_auth_status_payload(
    raw_stdout: str,
    returncode: int,
    raw_stderr: str = "",
) -> tuple[str, str, str, str | None]:
    """Validate ``claude auth status`` JSON output for strict first-party subscription login.

    Returns ``(auth_method, api_provider, subscription_type, login_expires_at)``.
    Rejects API-key, apiKeyHelper, Console-only, logged-out, and third-party provider states.
    """
    txt = (raw_stdout or "").strip()
    data: dict[str, Any] | None = None
    if txt:
        try:
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                data = parsed
        except ValueError:
            data = None

    if data is None:
        safe_err = redact_secrets(raw_stderr or txt)[:300]
        raise ClaudeAuthenticationError(
            f"Could not verify Claude CLI authentication via 'claude auth status' "
            f"(exit={returncode}): {safe_err or 'malformed status output'}."
        )

    logged_in = data.get("loggedIn") is True
    auth_method = str(data.get("authMethod") or "none").strip()
    api_provider = str(data.get("apiProvider") or "firstParty").strip()
    raw_sub = data.get("subscriptionType")
    sub_type = str(raw_sub).strip() if raw_sub is not None else ""
    expires_at = (
        str(data.get("loginExpiresAt")).strip()
        if data.get("loginExpiresAt") is not None
        else None
    )

    # 1. Reject third-party cloud providers (Bedrock, Vertex, Foundry, custom gateways)
    if api_provider != "firstParty" or auth_method.lower() == "third_party":
        raise ClaudeConflictingCredentialsError(
            f"Third-party provider authentication rejected for subscription backend "
            f"(apiProvider={api_provider!r}, authMethod={auth_method!r}). "
            "Use first-party Claude subscription login ('claude auth login')."
        )

    # 2. Reject paid API key and apiKeyHelper credential flows
    if auth_method.lower() in {"api_key", "api_key_helper"}:
        raise ClaudeConflictingCredentialsError(
            f"API-key authentication rejected for subscription backend "
            f"(authMethod={auth_method!r}). Remove ANTHROPIC_API_KEY / apiKeyHelper from "
            "Claude settings and authenticate via 'claude auth login' with your subscription."
        )

    # 3. Require active logged-in session
    if not logged_in or returncode != 0 or auth_method.lower() in {"", "none"}:
        raise ClaudeAuthenticationError(
            f"Claude Code CLI is not logged in (loggedIn={logged_in}, authMethod={auth_method!r}). "
            "Run 'claude auth login' and sign in with your Claude subscription."
        )

    # 4. Require official subscription auth method (reject unknown/custom gateway methods)
    if auth_method not in {"claude.ai", "oauth_token"}:
        raise ClaudeConflictingCredentialsError(
            f"Unsupported authentication method {auth_method!r} for subscription backend; "
            "expected 'claude.ai' subscription sign-in."
        )

    # 5. Reject Console-only / non-subscription accounts (where subscriptionType is null/api/console)
    if sub_type.lower() in {"", "none", "null", "api", "console"}:
        raise ClaudeConflictingCredentialsError(
            f"Active login does not report a Claude subscription plan "
            f"(authMethod={auth_method!r}, subscriptionType={raw_sub!r}). "
            "Sign out of Console API billing ('claude auth logout') and run 'claude auth login' "
            "with your Claude subscription account."
        )

    return auth_method, api_provider, sub_type, expires_at


def _parse_and_validate_version(returncode: int, stdout: str, stderr: str) -> str:
    txt = (stdout or "").strip()
    if returncode != 0 or not txt:
        safe_err = redact_secrets(stderr or stdout)[:240]
        raise ClaudeCLIVersionError(
            f"Failed to determine Claude Code CLI version (exit={returncode}): {safe_err}"
        )
    semver = parse_semver_tuple(txt)
    if semver is None:
        raise ClaudeCLIVersionError(
            f"Unrecognized 'claude --version' output: {redact_secrets(txt)[:160]!r}"
        )
    if semver < MIN_CLAUDE_5_5_VERSION:
        warnings.warn(
            f"Installed Claude Code CLI version {'.'.join(map(str, semver))} is older than "
            f"{'.'.join(map(str, MIN_CLAUDE_5_5_VERSION))}, which Anthropic documents as the "
            "minimum version for Claude Sonnet/Haiku 5.5. Consider running 'claude update'.",
            RuntimeWarning,
            stacklevel=2,
        )
    return f"{semver[0]}.{semver[1]}.{semver[2]}"


def verify_claude_cli_ready(
    config: ClaudeBackendConfig | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> ClaudeCLIPreflightInfo:
    """Verify official Claude CLI installation, version, and subscription authentication."""
    cfg = config or ClaudeBackendConfig.from_env(backend="cli", environ=environ)
    cli_bin = resolve_claude_cli_binary(cfg.cli_path)
    clean_env, stripped = build_sanitized_cli_env(environ)

    with tempfile.TemporaryDirectory(prefix="claude_cli_preflight_") as tmp_dir:
        v_rc, v_out, v_err = _run_cli_subprocess_sync(
            [cli_bin, "--version"],
            stdin_bytes=None,
            env=clean_env,
            cwd=tmp_dir,
            timeout_sec=min(cfg.timeout_sec, 15.0),
        )
        version = _parse_and_validate_version(v_rc, v_out, v_err)

        a_rc, a_out, a_err = _run_cli_subprocess_sync(
            [cli_bin, "auth", "status"],
            stdin_bytes=None,
            env=clean_env,
            cwd=tmp_dir,
            timeout_sec=min(cfg.timeout_sec, 15.0),
        )
        auth_method, api_provider, sub_type, expires_at = validate_auth_status_payload(
            a_out, a_rc, a_err
        )

    return ClaudeCLIPreflightInfo(
        cli_path=cli_bin,
        claude_code_version=version,
        logged_in=True,
        auth_method=auth_method,
        api_provider=api_provider,
        subscription_type=sub_type,
        login_expires_at=expires_at,
        stripped_env_vars=tuple(stripped),
    )


async def verify_claude_cli_ready_async(
    config: ClaudeBackendConfig | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> ClaudeCLIPreflightInfo:
    """Async counterpart to ``verify_claude_cli_ready``."""
    cfg = config or ClaudeBackendConfig.from_env(backend="cli", environ=environ)
    cli_bin = resolve_claude_cli_binary(cfg.cli_path)
    clean_env, stripped = build_sanitized_cli_env(environ)

    with tempfile.TemporaryDirectory(prefix="claude_cli_preflight_") as tmp_dir:
        v_rc, v_out, v_err = await _run_cli_subprocess_async(
            [cli_bin, "--version"],
            stdin_bytes=None,
            env=clean_env,
            cwd=tmp_dir,
            timeout_sec=min(cfg.timeout_sec, 15.0),
        )
        version = _parse_and_validate_version(v_rc, v_out, v_err)

        a_rc, a_out, a_err = await _run_cli_subprocess_async(
            [cli_bin, "auth", "status"],
            stdin_bytes=None,
            env=clean_env,
            cwd=tmp_dir,
            timeout_sec=min(cfg.timeout_sec, 15.0),
        )
        auth_method, api_provider, sub_type, expires_at = validate_auth_status_payload(
            a_out, a_rc, a_err
        )

    return ClaudeCLIPreflightInfo(
        cli_path=cli_bin,
        claude_code_version=version,
        logged_in=True,
        auth_method=auth_method,
        api_provider=api_provider,
        subscription_type=sub_type,
        login_expires_at=expires_at,
        stripped_env_vars=tuple(stripped),
    )


# ---------------------------------------------------------------------------
# CLI Command Construction, Envelope Parsing & Error Classification
# ---------------------------------------------------------------------------


def build_claude_cli_command(
    cli_binary: str,
    *,
    model: str,
    system_prompt: str = "",
    temp_dir: str | Path,
    effort: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
) -> list[str]:
    """Build the isolated non-interactive ``claude -p`` argument vector (never uses shell)."""
    exact_model = validate_exact_model_id(model)
    cmd: list[str] = [
        cli_binary,
        "-p",
        "--model",
        exact_model,
        "--output-format",
        "json",
        "--tools",
        "",
        "--disallowedTools",
        "mcp__*",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--setting-sources",
        "user",
        "--disable-slash-commands",
    ]
    if effort is not None:
        norm_effort = str(effort).strip().lower()
        if norm_effort not in VALID_EFFORT_LEVELS:
            raise UnsupportedClaudeParameterError(
                f"Invalid Claude effort level {effort!r}; expected one of {sorted(VALID_EFFORT_LEVELS)}."
            )
        cmd.extend(["--effort", norm_effort])

    if system_prompt:
        sp_bytes = system_prompt.encode("utf-8")
        if len(sp_bytes) > SYSTEM_PROMPT_FILE_THRESHOLD_BYTES:
            sp_file = Path(temp_dir) / "system_prompt.txt"
            sp_file.write_bytes(sp_bytes)
            try:
                os.chmod(sp_file, 0o600)
            except OSError:
                pass
            cmd.extend(["--system-prompt-file", str(sp_file)])
        else:
            cmd.extend(["--system-prompt", system_prompt])

    if json_schema is not None:
        if not isinstance(json_schema, Mapping):
            raise UnsupportedClaudeParameterError("json_schema must be a JSON Schema mapping/dict.")
        compact_schema = json.dumps(dict(json_schema), ensure_ascii=False, separators=(",", ":"))
        cmd.extend(["--json-schema", compact_schema])

    return cmd


_QUOTA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"usage limit", re.IGNORECASE),
    re.compile(r"plan limit", re.IGNORECASE),
    re.compile(r"subscription.*limit", re.IGNORECASE),
    re.compile(r"session limit", re.IGNORECASE),
    re.compile(r"weekly limit", re.IGNORECASE),
    re.compile(r"\b5[- ]hour limit\b", re.IGNORECASE),
    re.compile(r"hit your limit", re.IGNORECASE),
    re.compile(r"reached your.*limit", re.IGNORECASE),
    re.compile(r"quota.*(?:exceeded|exhausted|reached)", re.IGNORECASE),
    re.compile(r"out of (?:extra )?usage", re.IGNORECASE),
    re.compile(r"upgrade your plan", re.IGNORECASE),
    re.compile(r"resets? at \d", re.IGNORECASE),
)

_AUTH_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"not logged in", re.IGNORECASE),
    re.compile(r"please run /login", re.IGNORECASE),
    re.compile(r"claude auth login", re.IGNORECASE),
    re.compile(r"login (?:expired|reached its time limit)", re.IGNORECASE),
    re.compile(r"authentication[ _](?:error|failed)", re.IGNORECASE),
    re.compile(r"invalid (?:api key|bearer token|oauth|credentials)", re.IGNORECASE),
    re.compile(r"unauthorized", re.IGNORECASE),
    re.compile(r"oauth token.*expired", re.IGNORECASE),
)

_MODEL_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"model.*(?:not available|unavailable|not found|does not exist)", re.IGNORECASE),
    re.compile(r"(?:not_found_error|unknown model|invalid model|unsupported model)", re.IGNORECASE),
    re.compile(r"(?:do not|does not|don't) have access to.*model", re.IGNORECASE),
    re.compile(r"model.*not supported on your (?:plan|subscription|account)", re.IGNORECASE),
)

_TRANSIENT_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"overloaded", re.IGNORECASE),
    re.compile(r"\b(?:500|502|503|504|529)\b"),
    re.compile(r"temporarily unavailable", re.IGNORECASE),
    re.compile(r"internal server error", re.IGNORECASE),
    re.compile(r"connection (?:reset|refused|aborted|error)", re.IGNORECASE),
    re.compile(r"(?:econnreset|etimedout|enotfound|fetch failed)", re.IGNORECASE),
    re.compile(r"rate_limit_error", re.IGNORECASE),
)


def classify_cli_failure(
    *,
    returncode: int,
    diagnostic: str,
    subtype: str | None = None,
    api_error_status: int | None = None,
) -> ClaudeBackendError:
    """Classify a CLI error envelope or non-zero exit into a typed exception."""
    safe_msg = redact_secrets(diagnostic).strip() or f"Claude CLI failed with exit code {returncode}"

    if subtype == "error_max_budget_usd" or any(p.search(safe_msg) for p in _QUOTA_PATTERNS):
        return ClaudeSubscriptionQuotaError(
            f"Claude subscription usage quota exhausted: {safe_msg}. "
            "Automatic fallback to the paid Anthropic API is disabled; wait for your "
            "subscription window to reset or explicitly switch CLAUDE_BACKEND=api."
        )

    if api_error_status in {401, 403} and not any(p.search(safe_msg) for p in _MODEL_ERROR_PATTERNS):
        if any(p.search(safe_msg) for p in _AUTH_ERROR_PATTERNS) or api_error_status == 401:
            return ClaudeAuthenticationError(
                f"Claude CLI authentication failed (status={api_error_status}): {safe_msg}"
            )

    if any(p.search(safe_msg) for p in _AUTH_ERROR_PATTERNS):
        return ClaudeAuthenticationError(f"Claude CLI authentication error: {safe_msg}")

    if api_error_status == 404 or any(p.search(safe_msg) for p in _MODEL_ERROR_PATTERNS):
        return ClaudeModelUnavailableError(
            f"Requested Claude model is unavailable under your subscription: {safe_msg}"
        )

    if subtype == "error_max_structured_output_retries":
        return ClaudeMalformedResponseError(
            f"Claude CLI failed structured JSON Schema validation retries: {safe_msg}"
        )

    if api_error_status in {429, 500, 502, 503, 504, 529} or any(
        p.search(safe_msg) for p in _TRANSIENT_ERROR_PATTERNS
    ):
        return ClaudeTransientError(f"Transient Claude CLI error: {safe_msg}")

    return ClaudeSubprocessError(
        f"Claude CLI execution failed (exit={returncode}, subtype={subtype!r}): {safe_msg}"
    )


def _extract_cli_envelope(stdout: str) -> dict[str, Any] | None:
    """Parse the outer ``--output-format json`` CLI result envelope.

    Strictly checks envelope structural markers (``type == 'result'``) so inner
    JSON generated by the model is never confused with the CLI envelope.
    """
    stripped = (stdout or "").strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict) and parsed.get("type") == "result":
            return parsed
        # Handle JSON array output format emitted by some older Claude Code builds
        if isinstance(parsed, list):
            for item in reversed(parsed):
                if isinstance(item, dict) and item.get("type") == "result":
                    return item
    except ValueError:
        pass

    # Fallback for multi-line stdout where informational lines preceded the final JSON envelope
    for line in reversed(stripped.splitlines()):
        cand = line.strip()
        if not (cand.startswith("{") and cand.endswith("}")):
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and obj.get("type") == "result":
                return obj
        except ValueError:
            continue
    return None


def _extract_inner_json(text: str) -> Any:
    """Parse model-generated JSON content from inner ``result`` text."""
    raw = (text or "").strip()
    if not raw:
        raise ClaudeMalformedResponseError("Empty model output where JSON content was expected.")

    try:
        return json.loads(raw)
    except ValueError:
        pass

    fence_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", raw, flags=re.IGNORECASE)
    if fence_match:
        fenced = fence_match.group(1).strip()
        try:
            return json.loads(fenced)
        except ValueError:
            pass

    first_brace, last_brace = raw.find("{"), raw.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        try:
            return json.loads(raw[first_brace : last_brace + 1])
        except ValueError:
            pass

    first_bracket, last_bracket = raw.find("["), raw.rfind("]")
    if first_bracket >= 0 and last_bracket > first_bracket:
        try:
            return json.loads(raw[first_bracket : last_bracket + 1])
        except ValueError:
            pass

    raise ClaudeMalformedResponseError(
        f"Model response did not contain valid JSON: {redact_secrets(raw)[:240]!r}"
    )


def _derive_schema_from_model(response_model: Any) -> dict[str, Any] | None:
    """Extract a JSON Schema dict if ``response_model`` is a Pydantic model class."""
    if response_model is None:
        return None
    if hasattr(response_model, "model_json_schema") and callable(response_model.model_json_schema):
        schema = response_model.model_json_schema()
        return dict(schema) if isinstance(schema, Mapping) else None
    if hasattr(response_model, "schema") and callable(response_model.schema):
        schema = response_model.schema()
        return dict(schema) if isinstance(schema, Mapping) else None
    return None


def validate_structured_payload(payload: Any, response_model: type[T] | None = None) -> Any:
    """Validate parsed inner JSON against an optional Pydantic model or Python dataclass."""
    if response_model is None:
        return payload
    try:
        if hasattr(response_model, "model_validate") and callable(
            getattr(response_model, "model_validate")
        ):
            return response_model.model_validate(payload)  # type: ignore[attr-defined]
        if hasattr(response_model, "parse_obj") and callable(
            getattr(response_model, "parse_obj")
        ):
            return response_model.parse_obj(payload)  # type: ignore[attr-defined]
        if dataclasses.is_dataclass(response_model) and isinstance(payload, Mapping):
            return response_model(**dict(payload))
    except Exception as exc:  # noqa: BLE001
        raise ClaudeMalformedResponseError(
            f"Structured output failed {getattr(response_model, '__name__', response_model)} "
            f"schema validation: {exc}"
        ) from exc
    return payload


def parse_claude_cli_response(
    *,
    returncode: int,
    stdout: str,
    stderr: str,
    requested_model: str,
    expect_json: bool = False,
    response_model: Any = None,
) -> tuple[str, Any, dict[str, Any]]:
    """Parse and validate a ``claude -p --output-format json`` response.

    Returns ``(text, structured_output, parsed_metrics)`` where ``parsed_metrics``
    holds normalized token counts, actual model, request/session IDs, stop_reason,
    and client-side cost estimates.
    """
    envelope = _extract_cli_envelope(stdout)
    if envelope is None:
        if returncode != 0:
            raise classify_cli_failure(
                returncode=returncode,
                diagnostic=(stderr or stdout or f"Non-zero exit code {returncode}"),
            )
        raise ClaudeMalformedResponseError(
            f"Malformed or non-JSON envelope from Claude CLI: {redact_secrets(stdout or stderr)[:240]!r}"
        )

    is_error = bool(envelope.get("is_error"))
    subtype = str(envelope.get("subtype") or "")
    api_status_raw = envelope.get("api_error_status")
    api_status = int(api_status_raw) if isinstance(api_status_raw, int) else None

    if is_error or returncode != 0 or (subtype and subtype != "success"):
        err_parts: list[str] = []
        if isinstance(envelope.get("result"), str) and envelope["result"].strip():
            err_parts.append(envelope["result"].strip())
        if isinstance(envelope.get("errors"), list):
            err_parts.extend(str(e) for e in envelope["errors"] if e)
        if stderr and stderr.strip():
            err_parts.append(stderr.strip())
        diag = " | ".join(err_parts) or f"subtype={subtype!r} exit={returncode}"
        raise classify_cli_failure(
            returncode=returncode,
            diagnostic=diag,
            subtype=subtype,
            api_error_status=api_status,
        )

    # Extract usage and modelUsage
    usage = envelope.get("usage") if isinstance(envelope.get("usage"), Mapping) else {}
    model_usage = (
        envelope.get("modelUsage") if isinstance(envelope.get("modelUsage"), Mapping) else {}
    )

    def _int_metric(mapping: Mapping[str, Any], *keys: str) -> int:
        for k in keys:
            v = mapping.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return max(0, int(v))
        return 0

    in_tok = _int_metric(usage, "input_tokens", "inputTokens")
    out_tok = _int_metric(usage, "output_tokens", "outputTokens")
    cache_read = _int_metric(usage, "cache_read_input_tokens", "cacheReadInputTokens")
    cache_create = _int_metric(usage, "cache_creation_input_tokens", "cacheCreationInputTokens")

    actual_model: str | None = None
    if model_usage:
        reported_models = [str(k).strip() for k in model_usage.keys() if str(k).strip()]
        if reported_models:
            for rep_m in reported_models:
                if not _models_compatible(requested_model, rep_m):
                    raise ClaudeModelUnavailableError(
                        f"Model substitution refused: requested {requested_model!r}, "
                        f"but Claude CLI reported execution on {rep_m!r}."
                    )
            actual_model = reported_models[0]
            if in_tok == 0 and out_tok == 0:
                in_tok = sum(
                    _int_metric(v, "inputTokens", "input_tokens")
                    for v in model_usage.values()
                    if isinstance(v, Mapping)
                )
                out_tok = sum(
                    _int_metric(v, "outputTokens", "output_tokens")
                    for v in model_usage.values()
                    if isinstance(v, Mapping)
                )
                cache_read = sum(
                    _int_metric(v, "cacheReadInputTokens", "cache_read_input_tokens")
                    for v in model_usage.values()
                    if isinstance(v, Mapping)
                )
                cache_create = sum(
                    _int_metric(v, "cacheCreationInputTokens", "cache_creation_input_tokens")
                    for v in model_usage.values()
                    if isinstance(v, Mapping)
                )
    elif isinstance(envelope.get("model"), str) and envelope["model"].strip():
        rep_m = envelope["model"].strip()
        if not _models_compatible(requested_model, rep_m):
            raise ClaudeModelUnavailableError(
                f"Model substitution refused: requested {requested_model!r}, "
                f"but Claude CLI reported execution on {rep_m!r}."
            )
        actual_model = rep_m

    stop_reason = (
        str(envelope.get("stop_reason"))
        if isinstance(envelope.get("stop_reason"), str)
        else "end_turn"
    )
    if stop_reason.lower() == "refusal":
        raise ClaudeEmptyResponseError(
            f"Claude refused the request (stop_reason='refusal', model={actual_model or requested_model!r})."
        )

    has_structured = "structured_output" in envelope and envelope.get("structured_output") is not None
    raw_result = envelope.get("result")
    if raw_result is None and has_structured:
        result_text = json.dumps(envelope["structured_output"], ensure_ascii=False)
    elif isinstance(raw_result, str):
        result_text = raw_result
    else:
        raise ClaudeMalformedResponseError(
            "Claude CLI JSON envelope omitted string 'result' and 'structured_output'."
        )

    structured_obj: Any = None
    if expect_json or response_model is not None or has_structured:
        if has_structured:
            raw_inner = envelope["structured_output"]
        else:
            raw_inner = _extract_inner_json(result_text)
        structured_obj = validate_structured_payload(raw_inner, response_model=response_model)
        if not result_text.strip() and structured_obj is not None:
            result_text = json.dumps(
                structured_obj.model_dump()
                if hasattr(structured_obj, "model_dump")
                else (
                    dataclasses.asdict(structured_obj)
                    if dataclasses.is_dataclass(structured_obj)
                    else structured_obj
                ),
                ensure_ascii=False,
            )

    if not result_text.strip():
        raise ClaudeEmptyResponseError(
            f"Claude CLI returned an empty response (model={actual_model or requested_model!r}, "
            f"stop_reason={stop_reason!r})."
        )

    raw_cost = envelope.get("total_cost_usd")
    cli_cost_est = (
        float(raw_cost)
        if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool)
        else None
    )
    dur_api_ms = envelope.get("duration_api_ms")
    api_dur_s = (
        float(dur_api_ms) / 1000.0
        if isinstance(dur_api_ms, (int, float)) and not isinstance(dur_api_ms, bool)
        else None
    )

    metrics = {
        "actual_model": actual_model,
        "request_id": str(envelope["uuid"]) if envelope.get("uuid") else None,
        "session_id": str(envelope["session_id"]) if envelope.get("session_id") else None,
        "stop_reason": stop_reason,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_create,
        "total_prompt_tokens": in_tok + cache_read + cache_create,
        "cli_reported_cost_estimate_usd": cli_cost_est,
        "api_duration_sec": api_dur_s,
    }
    return result_text, structured_obj, metrics


# ---------------------------------------------------------------------------
# Explicit Handling of Unsupported CLI Generation Parameters
# ---------------------------------------------------------------------------


def _handle_cli_parameter_compatibility(
    *,
    model: str,
    policy: Literal["error", "warn"],
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    stop_sequences: list[str] | None = None,
    image_paths: list[str] | None = None,
    pdf_path: str | Path | None = None,
) -> list[str]:
    """Enforce explicit parameter validation for ``claude -p`` text execution.

    - Multimodal inputs (``image_paths``, native ``pdf_path``) and unsupported
      sampling controls (``top_p``, ``top_k``, ``seed``, ``stop_sequences``) ALWAYS
      raise ``UnsupportedClaudeParameterError``.
    - ``temperature`` and ``max_tokens`` raise ``UnsupportedClaudeParameterError``
      under ``policy='error'`` (the default for direct ``call_claude`` calls) and
      emit an explicit warning + audit metadata record under ``policy='warn'``
      (used by legacy stage adapters that carry stage token/temperature structs).
    """
    if image_paths:
        raise UnsupportedClaudeParameterError(
            "Claude CLI backend (with built-in tools disabled) accepts text stdin only and "
            "cannot attach image_paths. Switch CLAUDE_BACKEND=api for vision requests."
        )
    if pdf_path is not None:
        raise UnsupportedClaudeParameterError(
            "Claude CLI backend accepts text stdin only and cannot attach binary PDF blocks. "
            "Use extracted PDF text mode (--text-mode / use_native_pdf=False) or switch CLAUDE_BACKEND=api."
        )

    hard_unsupported: list[str] = []
    if top_p is not None:
        hard_unsupported.append(f"top_p={top_p!r}")
    if top_k is not None:
        hard_unsupported.append(f"top_k={top_k!r}")
    if seed is not None:
        hard_unsupported.append(f"seed={seed!r}")
    if stop_sequences is not None:
        hard_unsupported.append("stop_sequences")
    if hard_unsupported:
        raise UnsupportedClaudeParameterError(
            f"Claude Code CLI ('claude -p') does not support parameter(s): "
            f"{', '.join(hard_unsupported)}."
        )

    ignored: list[str] = []
    if temperature is not None:
        if policy == "error":
            raise UnsupportedClaudeParameterError(
                f"Claude Code CLI ('claude -p') does not support 'temperature' (got {temperature!r}); "
                "Claude 5.5 models also reject temperature on the Messages API. Omit 'temperature' "
                "and optionally set 'effort' ('low'|'medium'|'high'|'xhigh'|'max')."
            )
        ignored.append("temperature")
        if not _CLAUDE_OMIT_TEMP_RE.match(model):
            warnings.warn(
                f"Claude CLI backend does not support temperature={temperature!r}; parameter omitted.",
                UserWarning,
                stacklevel=3,
            )

    if max_tokens is not None:
        if policy == "error":
            raise UnsupportedClaudeParameterError(
                f"Claude Code CLI ('claude -p') has no '--max-tokens' flag (got max_tokens={max_tokens!r}). "
                "Omit 'max_tokens' or set unsupported_param_policy='warn' when adapting legacy stage configs."
            )
        ignored.append("max_tokens")
        logger.debug(
            "Claude CLI backend noted unsupported stage budget max_tokens=%d for model=%s",
            int(max_tokens),
            model,
        )

    return ignored


# ---------------------------------------------------------------------------
# ClaudeCLIBackend (Sync + Async)
# ---------------------------------------------------------------------------


class ClaudeCLIBackend:
    """Official subscription-authenticated Claude Code CLI backend."""

    def __init__(
        self,
        config: ClaudeBackendConfig | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config or ClaudeBackendConfig.from_env(backend="cli", environ=environ)
        self._environ = environ
        self._preflight_lock = threading.Lock()
        self._cached_preflight: ClaudeCLIPreflightInfo | None = None

    def verify_ready(self, *, force: bool = False) -> ClaudeCLIPreflightInfo:
        """Verify installation, version, and subscription authentication (cached per instance)."""
        with self._preflight_lock:
            if self._cached_preflight is not None and not force:
                return self._cached_preflight
            info = verify_claude_cli_ready(self.config, environ=self._environ)
            self._cached_preflight = info
            return info

    async def verify_ready_async(self, *, force: bool = False) -> ClaudeCLIPreflightInfo:
        if self._cached_preflight is not None and not force:
            return self._cached_preflight
        info = await verify_claude_cli_ready_async(self.config, environ=self._environ)
        with self._preflight_lock:
            self._cached_preflight = info
        return info

    def _validate_prompt_bytes(self, prompt: str) -> bytes:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")
        prompt_bytes = prompt.encode("utf-8")
        if len(prompt_bytes) > MAX_CLI_STDIN_BYTES:
            raise UnsupportedClaudeParameterError(
                f"Prompt size ({len(prompt_bytes)} bytes) exceeds Claude Code CLI's "
                f"10 MiB piped-stdin limit ({MAX_CLI_STDIN_BYTES} bytes)."
            )
        return prompt_bytes

    def generate_detailed(
        self,
        prompt: str,
        *,
        model: str = CLAUDE_SONNET_5_5,
        system_prompt: str = "",
        effort: str | None = None,
        json_schema: Mapping[str, Any] | None = None,
        response_model: Any = None,
        expect_json: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        stop_sequences: list[str] | None = None,
        image_paths: list[str] | None = None,
        pdf_path: str | Path | None = None,
        prompt_template_version: str = "",
        use_cache: bool | None = None,
        independent_replication: bool = False,
        log_path: Path | None = None,
    ) -> ClaudeCallResult:
        """Execute a synchronous non-interactive Claude CLI generation call."""
        t_start = time.monotonic()
        exact_model = validate_exact_model_id(model)
        prompt_bytes = self._validate_prompt_bytes(prompt)
        ignored_params = _handle_cli_parameter_compatibility(
            model=exact_model,
            policy=self.config.unsupported_param_policy,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            stop_sequences=stop_sequences,
            image_paths=image_paths,
            pdf_path=pdf_path,
        )

        derived_schema = (
            dict(json_schema)
            if json_schema is not None
            else _derive_schema_from_model(response_model)
        )
        effective_log_path = log_path or self.config.log_path

        cache_active = (
            self.config.cache_enabled if use_cache is None else bool(use_cache)
        )
        if independent_replication:
            cache_status: Literal["disabled", "miss", "hit", "bypassed_replication"] = (
                "bypassed_replication" if cache_active else "disabled"
            )
            cache_active = False
        else:
            cache_status = "miss" if cache_active else "disabled"

        cache_key = ""
        cache_store: ClaudeResponseCache | None = None
        if cache_active:
            cache_store = ClaudeResponseCache(self.config.cache_dir)
            cache_key = compute_claude_cache_key(
                backend="cli",
                model=exact_model,
                prompt=prompt,
                system_prompt=system_prompt,
                effort=effort,
                json_schema=derived_schema,
                prompt_template_version=prompt_template_version,
            )
            cached = cache_store.get(cache_key)
            if cached is not None:
                structured_cached = cached.get("structured_output")
                if response_model is not None and structured_cached is not None:
                    structured_cached = validate_structured_payload(
                        structured_cached, response_model=response_model
                    )
                meta = ClaudeCallMetadata(
                    timestamp=_utc_now_iso(),
                    backend="cli",
                    requested_model=exact_model,
                    actual_model=cached.get("actual_model") or exact_model,
                    claude_code_version=cached.get("claude_code_version"),
                    duration_sec=time.monotonic() - t_start,
                    cache_status="hit",
                    retry_count=0,
                    success=True,
                    stop_reason=cached.get("stop_reason") or "end_turn",
                    billing_mode="subscription_included",
                    billed_cost_usd=0.0,
                    estimated_api_equivalent_cost_usd=0.0,
                    ignored_parameters=ignored_params,
                    prompt_template_version=prompt_template_version,
                )
                _emit_call_metadata(meta, effective_log_path)
                return ClaudeCallResult(
                    text=str(cached["text"]),
                    metadata=meta,
                    structured_output=structured_cached,
                )

        sem = _CONCURRENCY_REGISTRY.get_thread_semaphore(self.config.max_concurrency)
        retry_count = 0
        preflight: ClaudeCLIPreflightInfo | None = None
        clean_env, stripped_vars = build_sanitized_cli_env(self._environ)

        with sem:
            try:
                preflight = self.verify_ready()
            except ClaudeBackendError as exc:
                meta = ClaudeCallMetadata(
                    timestamp=_utc_now_iso(),
                    backend="cli",
                    requested_model=exact_model,
                    duration_sec=time.monotonic() - t_start,
                    cache_status=cache_status,
                    retry_count=0,
                    success=False,
                    error_category=exc.error_category,
                    billing_mode="subscription_included",
                    billed_cost_usd=0.0,
                    stripped_env_vars=stripped_vars,
                    ignored_parameters=ignored_params,
                    prompt_template_version=prompt_template_version,
                )
                _emit_call_metadata(meta, effective_log_path)
                raise

            max_attempts = 1 + int(self.config.max_retries)
            last_err: ClaudeBackendError | None = None

            for attempt_idx in range(max_attempts):
                retry_count = attempt_idx
                try:
                    with tempfile.TemporaryDirectory(prefix="claude_cli_isolated_") as tmp_dir:
                        cmd = build_claude_cli_command(
                            preflight.cli_path,
                            model=exact_model,
                            system_prompt=system_prompt,
                            temp_dir=tmp_dir,
                            effort=effort,
                            json_schema=derived_schema,
                        )
                        rc, stdout, stderr = _run_cli_subprocess_sync(
                            cmd,
                            stdin_bytes=prompt_bytes,
                            env=clean_env,
                            cwd=tmp_dir,
                            timeout_sec=self.config.timeout_sec,
                        )
                    text, structured_obj, metrics = parse_claude_cli_response(
                        returncode=rc,
                        stdout=stdout,
                        stderr=stderr,
                        requested_model=exact_model,
                        expect_json=expect_json,
                        response_model=response_model,
                    )
                    est_usd = _estimate_api_equivalent_usd(
                        metrics["actual_model"] or exact_model,
                        total_prompt_tokens=metrics["total_prompt_tokens"],
                        output_tokens=metrics["output_tokens"],
                        cache_read_tokens=metrics["cache_read_input_tokens"],
                        cache_creation_tokens=metrics["cache_creation_input_tokens"],
                    )
                    if est_usd == 0.0 and metrics["cli_reported_cost_estimate_usd"]:
                        est_usd = float(metrics["cli_reported_cost_estimate_usd"])

                    meta = ClaudeCallMetadata(
                        timestamp=_utc_now_iso(),
                        backend="cli",
                        requested_model=exact_model,
                        actual_model=metrics["actual_model"] or exact_model,
                        claude_code_version=preflight.claude_code_version,
                        request_id=metrics["request_id"],
                        session_id=metrics["session_id"],
                        duration_sec=time.monotonic() - t_start,
                        api_duration_sec=metrics["api_duration_sec"],
                        input_tokens=metrics["input_tokens"],
                        output_tokens=metrics["output_tokens"],
                        cache_read_input_tokens=metrics["cache_read_input_tokens"],
                        cache_creation_input_tokens=metrics["cache_creation_input_tokens"],
                        total_prompt_tokens=metrics["total_prompt_tokens"],
                        cache_status=cache_status,
                        retry_count=retry_count,
                        success=True,
                        stop_reason=metrics["stop_reason"],
                        billing_mode="subscription_included",
                        billed_cost_usd=0.0,
                        estimated_api_equivalent_cost_usd=est_usd,
                        cli_reported_cost_estimate_usd=metrics["cli_reported_cost_estimate_usd"],
                        stripped_env_vars=stripped_vars,
                        ignored_parameters=ignored_params,
                        prompt_template_version=prompt_template_version,
                    )
                    if cache_store is not None and cache_key:
                        raw_struct = (
                            structured_obj.model_dump()
                            if hasattr(structured_obj, "model_dump")
                            else (
                                dataclasses.asdict(structured_obj)
                                if dataclasses.is_dataclass(structured_obj)
                                else structured_obj
                            )
                        )
                        cache_store.put(
                            cache_key,
                            text=text,
                            structured_output=raw_struct,
                            metadata=meta,
                        )
                    _emit_call_metadata(meta, effective_log_path)
                    return ClaudeCallResult(
                        text=text,
                        metadata=meta,
                        structured_output=structured_obj,
                    )
                except ClaudeBackendError as exc:
                    last_err = exc
                    if not exc.retryable or attempt_idx >= max_attempts - 1:
                        meta = ClaudeCallMetadata(
                            timestamp=_utc_now_iso(),
                            backend="cli",
                            requested_model=exact_model,
                            claude_code_version=preflight.claude_code_version,
                            duration_sec=time.monotonic() - t_start,
                            cache_status=cache_status,
                            retry_count=retry_count,
                            success=False,
                            error_category=exc.error_category,
                            billing_mode="subscription_included",
                            billed_cost_usd=0.0,
                            stripped_env_vars=stripped_vars,
                            ignored_parameters=ignored_params,
                            prompt_template_version=prompt_template_version,
                        )
                        _emit_call_metadata(meta, effective_log_path)
                        raise
                    backoff = self.config.retry_base_delay_sec * (2**attempt_idx) + random.uniform(
                        0.0, 0.25
                    )
                    time.sleep(min(backoff, 30.0))

        assert last_err is not None
        raise last_err

    async def generate_detailed_async(
        self,
        prompt: str,
        *,
        model: str = CLAUDE_SONNET_5_5,
        system_prompt: str = "",
        effort: str | None = None,
        json_schema: Mapping[str, Any] | None = None,
        response_model: Any = None,
        expect_json: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        stop_sequences: list[str] | None = None,
        image_paths: list[str] | None = None,
        pdf_path: str | Path | None = None,
        prompt_template_version: str = "",
        use_cache: bool | None = None,
        independent_replication: bool = False,
        log_path: Path | None = None,
    ) -> ClaudeCallResult:
        """Execute an asynchronous non-interactive Claude CLI generation call."""
        t_start = time.monotonic()
        exact_model = validate_exact_model_id(model)
        prompt_bytes = self._validate_prompt_bytes(prompt)
        ignored_params = _handle_cli_parameter_compatibility(
            model=exact_model,
            policy=self.config.unsupported_param_policy,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            stop_sequences=stop_sequences,
            image_paths=image_paths,
            pdf_path=pdf_path,
        )

        derived_schema = (
            dict(json_schema)
            if json_schema is not None
            else _derive_schema_from_model(response_model)
        )
        effective_log_path = log_path or self.config.log_path

        cache_active = (
            self.config.cache_enabled if use_cache is None else bool(use_cache)
        )
        if independent_replication:
            cache_status: Literal["disabled", "miss", "hit", "bypassed_replication"] = (
                "bypassed_replication" if cache_active else "disabled"
            )
            cache_active = False
        else:
            cache_status = "miss" if cache_active else "disabled"

        cache_key = ""
        cache_store: ClaudeResponseCache | None = None
        if cache_active:
            cache_store = ClaudeResponseCache(self.config.cache_dir)
            cache_key = compute_claude_cache_key(
                backend="cli",
                model=exact_model,
                prompt=prompt,
                system_prompt=system_prompt,
                effort=effort,
                json_schema=derived_schema,
                prompt_template_version=prompt_template_version,
            )
            cached = cache_store.get(cache_key)
            if cached is not None:
                structured_cached = cached.get("structured_output")
                if response_model is not None and structured_cached is not None:
                    structured_cached = validate_structured_payload(
                        structured_cached, response_model=response_model
                    )
                meta = ClaudeCallMetadata(
                    timestamp=_utc_now_iso(),
                    backend="cli",
                    requested_model=exact_model,
                    actual_model=cached.get("actual_model") or exact_model,
                    claude_code_version=cached.get("claude_code_version"),
                    duration_sec=time.monotonic() - t_start,
                    cache_status="hit",
                    retry_count=0,
                    success=True,
                    stop_reason=cached.get("stop_reason") or "end_turn",
                    billing_mode="subscription_included",
                    billed_cost_usd=0.0,
                    estimated_api_equivalent_cost_usd=0.0,
                    ignored_parameters=ignored_params,
                    prompt_template_version=prompt_template_version,
                )
                _emit_call_metadata(meta, effective_log_path)
                return ClaudeCallResult(
                    text=str(cached["text"]),
                    metadata=meta,
                    structured_output=structured_cached,
                )

        sem = _CONCURRENCY_REGISTRY.get_thread_semaphore(self.config.max_concurrency)
        clean_env, stripped_vars = build_sanitized_cli_env(self._environ)
        await asyncio.to_thread(sem.acquire)
        try:
            try:
                preflight = await self.verify_ready_async()
            except ClaudeBackendError as exc:
                meta = ClaudeCallMetadata(
                    timestamp=_utc_now_iso(),
                    backend="cli",
                    requested_model=exact_model,
                    duration_sec=time.monotonic() - t_start,
                    cache_status=cache_status,
                    retry_count=0,
                    success=False,
                    error_category=exc.error_category,
                    billing_mode="subscription_included",
                    billed_cost_usd=0.0,
                    stripped_env_vars=stripped_vars,
                    ignored_parameters=ignored_params,
                    prompt_template_version=prompt_template_version,
                )
                _emit_call_metadata(meta, effective_log_path)
                raise

            max_attempts = 1 + int(self.config.max_retries)
            last_err: ClaudeBackendError | None = None

            for attempt_idx in range(max_attempts):
                try:
                    with tempfile.TemporaryDirectory(prefix="claude_cli_isolated_") as tmp_dir:
                        cmd = build_claude_cli_command(
                            preflight.cli_path,
                            model=exact_model,
                            system_prompt=system_prompt,
                            temp_dir=tmp_dir,
                            effort=effort,
                            json_schema=derived_schema,
                        )
                        rc, stdout, stderr = await _run_cli_subprocess_async(
                            cmd,
                            stdin_bytes=prompt_bytes,
                            env=clean_env,
                            cwd=tmp_dir,
                            timeout_sec=self.config.timeout_sec,
                        )
                    text, structured_obj, metrics = parse_claude_cli_response(
                        returncode=rc,
                        stdout=stdout,
                        stderr=stderr,
                        requested_model=exact_model,
                        expect_json=expect_json,
                        response_model=response_model,
                    )
                    est_usd = _estimate_api_equivalent_usd(
                        metrics["actual_model"] or exact_model,
                        total_prompt_tokens=metrics["total_prompt_tokens"],
                        output_tokens=metrics["output_tokens"],
                        cache_read_tokens=metrics["cache_read_input_tokens"],
                        cache_creation_tokens=metrics["cache_creation_input_tokens"],
                    )
                    if est_usd == 0.0 and metrics["cli_reported_cost_estimate_usd"]:
                        est_usd = float(metrics["cli_reported_cost_estimate_usd"])

                    meta = ClaudeCallMetadata(
                        timestamp=_utc_now_iso(),
                        backend="cli",
                        requested_model=exact_model,
                        actual_model=metrics["actual_model"] or exact_model,
                        claude_code_version=preflight.claude_code_version,
                        request_id=metrics["request_id"],
                        session_id=metrics["session_id"],
                        duration_sec=time.monotonic() - t_start,
                        api_duration_sec=metrics["api_duration_sec"],
                        input_tokens=metrics["input_tokens"],
                        output_tokens=metrics["output_tokens"],
                        cache_read_input_tokens=metrics["cache_read_input_tokens"],
                        cache_creation_input_tokens=metrics["cache_creation_input_tokens"],
                        total_prompt_tokens=metrics["total_prompt_tokens"],
                        cache_status=cache_status,
                        retry_count=attempt_idx,
                        success=True,
                        stop_reason=metrics["stop_reason"],
                        billing_mode="subscription_included",
                        billed_cost_usd=0.0,
                        estimated_api_equivalent_cost_usd=est_usd,
                        cli_reported_cost_estimate_usd=metrics["cli_reported_cost_estimate_usd"],
                        stripped_env_vars=stripped_vars,
                        ignored_parameters=ignored_params,
                        prompt_template_version=prompt_template_version,
                    )
                    if cache_store is not None and cache_key:
                        raw_struct = (
                            structured_obj.model_dump()
                            if hasattr(structured_obj, "model_dump")
                            else (
                                dataclasses.asdict(structured_obj)
                                if dataclasses.is_dataclass(structured_obj)
                                else structured_obj
                            )
                        )
                        cache_store.put(
                            cache_key,
                            text=text,
                            structured_output=raw_struct,
                            metadata=meta,
                        )
                    _emit_call_metadata(meta, effective_log_path)
                    return ClaudeCallResult(
                        text=text,
                        metadata=meta,
                        structured_output=structured_obj,
                    )
                except ClaudeBackendError as exc:
                    last_err = exc
                    if not exc.retryable or attempt_idx >= max_attempts - 1:
                        meta = ClaudeCallMetadata(
                            timestamp=_utc_now_iso(),
                            backend="cli",
                            requested_model=exact_model,
                            claude_code_version=preflight.claude_code_version,
                            duration_sec=time.monotonic() - t_start,
                            cache_status=cache_status,
                            retry_count=attempt_idx,
                            success=False,
                            error_category=exc.error_category,
                            billing_mode="subscription_included",
                            billed_cost_usd=0.0,
                            stripped_env_vars=stripped_vars,
                            ignored_parameters=ignored_params,
                            prompt_template_version=prompt_template_version,
                        )
                        _emit_call_metadata(meta, effective_log_path)
                        raise
                    backoff = self.config.retry_base_delay_sec * (2**attempt_idx) + random.uniform(
                        0.0, 0.25
                    )
                    await asyncio.sleep(min(backoff, 30.0))

            assert last_err is not None
            raise last_err
        finally:
            sem.release()


# ---------------------------------------------------------------------------
# Paid Anthropic Messages API Backend (Explicit CLAUDE_BACKEND=api Path)
# ---------------------------------------------------------------------------


def _build_api_messages_kwargs(
    *,
    prompt: str,
    model: str,
    system_prompt: str,
    max_tokens: int | None,
    temperature: float | None,
    effort: str | None,
    expect_json: bool,
    json_schema: Mapping[str, Any] | None,
) -> dict[str, Any]:
    effective_sys = system_prompt or ""
    if json_schema is not None:
        schema_txt = json.dumps(dict(json_schema), ensure_ascii=False)
        effective_sys = (
            f"{effective_sys}\n\nRespond ONLY with a valid JSON object matching this JSON Schema:\n{schema_txt}"
        ).strip()
    elif expect_json and "json" not in effective_sys.lower():
        effective_sys = f"{effective_sys}\n\nRespond ONLY with valid JSON.".strip()

    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": int(max_tokens) if max_tokens is not None else 8192,
        "messages": [{"role": "user", "content": prompt}],
    }
    if effective_sys:
        kwargs["system"] = effective_sys
    if _CLAUDE_OMIT_TEMP_RE.match(model):
        if effort:
            kwargs["output_config"] = {"effort": effort}
    elif temperature is not None:
        kwargs["temperature"] = temperature
    return kwargs


def _call_paid_anthropic_api_sync(
    prompt: str,
    *,
    model: str,
    system_prompt: str = "",
    max_tokens: int | None = None,
    temperature: float | None = None,
    effort: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
    response_model: Any = None,
    expect_json: bool = False,
    timeout_sec: float = 300.0,
    environ: Mapping[str, str] | None = None,
    prompt_template_version: str = "",
    log_path: Path | None = None,
) -> ClaudeCallResult:
    env = os.environ if environ is None else environ
    api_key = (env.get("ANTHROPIC_API_KEY") or "").strip()
    if not api_key:
        raise ClaudeAuthenticationError(
            "CLAUDE_BACKEND=api selected, but ANTHROPIC_API_KEY is not set."
        )
    import anthropic

    t_start = time.monotonic()
    exact_model = validate_exact_model_id(model)
    derived_schema = (
        dict(json_schema)
        if json_schema is not None
        else _derive_schema_from_model(response_model)
    )
    kwargs = _build_api_messages_kwargs(
        prompt=prompt,
        model=exact_model,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        effort=effort,
        expect_json=expect_json or response_model is not None,
        json_schema=derived_schema,
    )
    client = anthropic.Anthropic(api_key=api_key, timeout=timeout_sec)
    resp = client.messages.create(**kwargs)
    text = "".join(
        getattr(blk, "text", "") or ""
        for blk in (getattr(resp, "content", None) or ())
        if getattr(blk, "type", None) == "text"
    ).strip()
    stop_reason = str(getattr(resp, "stop_reason", "end_turn") or "end_turn")
    if not text:
        raise ClaudeEmptyResponseError(
            f"Anthropic API returned empty text (model={exact_model!r}, stop_reason={stop_reason!r})."
        )

    usage = getattr(resp, "usage", None)
    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
    cache_create = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
    total_p = in_tok + cache_read + cache_create
    actual_m = str(getattr(resp, "model", None) or exact_model)
    billed_usd = _estimate_api_equivalent_usd(
        actual_m,
        total_prompt_tokens=total_p,
        output_tokens=out_tok,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_create,
    )

    structured_obj: Any = None
    if expect_json or response_model is not None or derived_schema is not None:
        raw_inner = _extract_inner_json(text)
        structured_obj = validate_structured_payload(raw_inner, response_model=response_model)

    meta = ClaudeCallMetadata(
        timestamp=_utc_now_iso(),
        backend="api",
        requested_model=exact_model,
        actual_model=actual_m,
        request_id=str(getattr(resp, "id", "")) or None,
        duration_sec=time.monotonic() - t_start,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_create,
        total_prompt_tokens=total_p,
        cache_status="disabled",
        retry_count=0,
        success=True,
        stop_reason=stop_reason,
        billing_mode="paid_api",
        billed_cost_usd=billed_usd,
        estimated_api_equivalent_cost_usd=billed_usd,
        prompt_template_version=prompt_template_version,
    )
    _emit_call_metadata(meta, log_path)
    return ClaudeCallResult(text=text, metadata=meta, structured_output=structured_obj)


async def _call_paid_anthropic_api_async(
    prompt: str,
    *,
    model: str,
    system_prompt: str = "",
    max_tokens: int | None = None,
    temperature: float | None = None,
    effort: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
    response_model: Any = None,
    expect_json: bool = False,
    timeout_sec: float = 300.0,
    environ: Mapping[str, str] | None = None,
    prompt_template_version: str = "",
    log_path: Path | None = None,
) -> ClaudeCallResult:
    env = os.environ if environ is None else environ
    api_key = (env.get("ANTHROPIC_API_KEY") or "").strip()
    if not api_key:
        raise ClaudeAuthenticationError(
            "CLAUDE_BACKEND=api selected, but ANTHROPIC_API_KEY is not set."
        )
    import anthropic

    t_start = time.monotonic()
    exact_model = validate_exact_model_id(model)
    derived_schema = (
        dict(json_schema)
        if json_schema is not None
        else _derive_schema_from_model(response_model)
    )
    kwargs = _build_api_messages_kwargs(
        prompt=prompt,
        model=exact_model,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        effort=effort,
        expect_json=expect_json or response_model is not None,
        json_schema=derived_schema,
    )
    client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_sec)
    resp = await client.messages.create(**kwargs)
    text = "".join(
        getattr(blk, "text", "") or ""
        for blk in (getattr(resp, "content", None) or ())
        if getattr(blk, "type", None) == "text"
    ).strip()
    stop_reason = str(getattr(resp, "stop_reason", "end_turn") or "end_turn")
    if not text:
        raise ClaudeEmptyResponseError(
            f"Anthropic API returned empty text (model={exact_model!r}, stop_reason={stop_reason!r})."
        )

    usage = getattr(resp, "usage", None)
    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
    cache_create = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
    total_p = in_tok + cache_read + cache_create
    actual_m = str(getattr(resp, "model", None) or exact_model)
    billed_usd = _estimate_api_equivalent_usd(
        actual_m,
        total_prompt_tokens=total_p,
        output_tokens=out_tok,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_create,
    )

    structured_obj: Any = None
    if expect_json or response_model is not None or derived_schema is not None:
        raw_inner = _extract_inner_json(text)
        structured_obj = validate_structured_payload(raw_inner, response_model=response_model)

    meta = ClaudeCallMetadata(
        timestamp=_utc_now_iso(),
        backend="api",
        requested_model=exact_model,
        actual_model=actual_m,
        request_id=str(getattr(resp, "id", "")) or None,
        duration_sec=time.monotonic() - t_start,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_create,
        total_prompt_tokens=total_p,
        cache_status="disabled",
        retry_count=0,
        success=True,
        stop_reason=stop_reason,
        billing_mode="paid_api",
        billed_cost_usd=billed_usd,
        estimated_api_equivalent_cost_usd=billed_usd,
        prompt_template_version=prompt_template_version,
    )
    _emit_call_metadata(meta, log_path)
    return ClaudeCallResult(text=text, metadata=meta, structured_output=structured_obj)


# ---------------------------------------------------------------------------
# Unified Public Application Calling Interface
# ---------------------------------------------------------------------------


def call_claude_detailed(
    prompt: str,
    model: str = CLAUDE_SONNET_5_5,
    *,
    system_prompt: str = "",
    backend: str | None = None,
    config: Mapping[str, Any] | None = None,
    effort: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
    response_model: Any = None,
    expect_json: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    stop_sequences: list[str] | None = None,
    image_paths: list[str] | None = None,
    pdf_path: str | Path | None = None,
    unsupported_param_policy: Literal["error", "warn"] = "error",
    prompt_template_version: str = "",
    use_cache: bool | None = None,
    independent_replication: bool = False,
    log_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> ClaudeCallResult:
    """Dispatch a Claude call to either ``CLAUDE_BACKEND=cli`` or ``CLAUDE_BACKEND=api``."""
    cfg = ClaudeBackendConfig.from_env(
        config,
        backend=backend,
        environ=environ,
        unsupported_param_policy=unsupported_param_policy,
        log_path=log_path,
    )
    if cfg.backend == "cli":
        cli = ClaudeCLIBackend(cfg, environ=environ)
        return cli.generate_detailed(
            prompt,
            model=model,
            system_prompt=system_prompt,
            effort=effort,
            json_schema=json_schema,
            response_model=response_model,
            expect_json=expect_json,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            stop_sequences=stop_sequences,
            image_paths=image_paths,
            pdf_path=pdf_path,
            prompt_template_version=prompt_template_version,
            use_cache=use_cache,
            independent_replication=independent_replication,
            log_path=cfg.log_path,
        )

    return _call_paid_anthropic_api_sync(
        prompt,
        model=model,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        effort=effort,
        json_schema=json_schema,
        response_model=response_model,
        expect_json=expect_json,
        timeout_sec=cfg.timeout_sec,
        environ=environ,
        prompt_template_version=prompt_template_version,
        log_path=cfg.log_path,
    )


async def call_claude_detailed_async(
    prompt: str,
    model: str = CLAUDE_SONNET_5_5,
    *,
    system_prompt: str = "",
    backend: str | None = None,
    config: Mapping[str, Any] | None = None,
    effort: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
    response_model: Any = None,
    expect_json: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    stop_sequences: list[str] | None = None,
    image_paths: list[str] | None = None,
    pdf_path: str | Path | None = None,
    unsupported_param_policy: Literal["error", "warn"] = "error",
    prompt_template_version: str = "",
    use_cache: bool | None = None,
    independent_replication: bool = False,
    log_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> ClaudeCallResult:
    """Async counterpart to ``call_claude_detailed``."""
    cfg = ClaudeBackendConfig.from_env(
        config,
        backend=backend,
        environ=environ,
        unsupported_param_policy=unsupported_param_policy,
        log_path=log_path,
    )
    if cfg.backend == "cli":
        cli = ClaudeCLIBackend(cfg, environ=environ)
        return await cli.generate_detailed_async(
            prompt,
            model=model,
            system_prompt=system_prompt,
            effort=effort,
            json_schema=json_schema,
            response_model=response_model,
            expect_json=expect_json,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            stop_sequences=stop_sequences,
            image_paths=image_paths,
            pdf_path=pdf_path,
            prompt_template_version=prompt_template_version,
            use_cache=use_cache,
            independent_replication=independent_replication,
            log_path=cfg.log_path,
        )

    return await _call_paid_anthropic_api_async(
        prompt,
        model=model,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        effort=effort,
        json_schema=json_schema,
        response_model=response_model,
        expect_json=expect_json,
        timeout_sec=cfg.timeout_sec,
        environ=environ,
        prompt_template_version=prompt_template_version,
        log_path=cfg.log_path,
    )


def call_claude(
    prompt: str,
    model: str = CLAUDE_SONNET_5_5,
    *,
    system_prompt: str = "",
    backend: str | None = None,
    config: Mapping[str, Any] | None = None,
    effort: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
    response_model: Any = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    stop_sequences: list[str] | None = None,
    unsupported_param_policy: Literal["error", "warn"] = "error",
    prompt_template_version: str = "",
    use_cache: bool | None = None,
    independent_replication: bool = False,
    log_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """High-level Claude call returning generated text (or validated structured object).

    Example::

        response = call_claude(
            prompt="Analyze the following research abstract.",
            model="claude-sonnet-5-5",
        )
    """
    res = call_claude_detailed(
        prompt=prompt,
        model=model,
        system_prompt=system_prompt,
        backend=backend,
        config=config,
        effort=effort,
        json_schema=json_schema,
        response_model=response_model,
        expect_json=(json_schema is not None or response_model is not None),
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        seed=seed,
        stop_sequences=stop_sequences,
        unsupported_param_policy=unsupported_param_policy,
        prompt_template_version=prompt_template_version,
        use_cache=use_cache,
        independent_replication=independent_replication,
        log_path=log_path,
        environ=environ,
    )
    if response_model is not None or json_schema is not None:
        return res.structured_output
    return res.text


async def call_claude_async(
    prompt: str,
    model: str = CLAUDE_SONNET_5_5,
    *,
    system_prompt: str = "",
    backend: str | None = None,
    config: Mapping[str, Any] | None = None,
    effort: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
    response_model: Any = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    stop_sequences: list[str] | None = None,
    unsupported_param_policy: Literal["error", "warn"] = "error",
    prompt_template_version: str = "",
    use_cache: bool | None = None,
    independent_replication: bool = False,
    log_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Async high-level Claude call returning generated text (or validated structured object)."""
    res = await call_claude_detailed_async(
        prompt=prompt,
        model=model,
        system_prompt=system_prompt,
        backend=backend,
        config=config,
        effort=effort,
        json_schema=json_schema,
        response_model=response_model,
        expect_json=(json_schema is not None or response_model is not None),
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        seed=seed,
        stop_sequences=stop_sequences,
        unsupported_param_policy=unsupported_param_policy,
        prompt_template_version=prompt_template_version,
        use_cache=use_cache,
        independent_replication=independent_replication,
        log_path=log_path,
        environ=environ,
    )
    if response_model is not None or json_schema is not None:
        return res.structured_output
    return res.text


def call_claude_json(
    prompt: str,
    model: str = CLAUDE_SONNET_5_5,
    *,
    system_prompt: str = "",
    backend: str | None = None,
    config: Mapping[str, Any] | None = None,
    effort: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
    response_model: Any = None,
    prompt_template_version: str = "",
    use_cache: bool | None = None,
    independent_replication: bool = False,
    log_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Generate and parse structured JSON from Claude across either CLI or API backend."""
    res = call_claude_detailed(
        prompt=prompt,
        model=model,
        system_prompt=system_prompt,
        backend=backend,
        config=config,
        effort=effort,
        json_schema=json_schema,
        response_model=response_model,
        expect_json=True,
        prompt_template_version=prompt_template_version,
        use_cache=use_cache,
        independent_replication=independent_replication,
        log_path=log_path,
        environ=environ,
    )
    return res.structured_output
