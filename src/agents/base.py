from __future__ import annotations

import json
import os
import re
import time
import warnings
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import anthropic  # type: ignore[import-not-found]
import yaml

from src import dataset_texts
from src import registry_resolver
from src.cost import extract_usage, record_usage
from src.skills import Skill, format_skills_for_prompt

_SKILLS_PLACEHOLDER = "{{SKILLS}}"

# Provider identifier kept on the agent so call_llm can branch without
# isinstance checks (which break when openai SDK isn't installed).
_PROVIDER_ANTHROPIC = "anthropic"
_PROVIDER_MINIMAX = "minimax"
_PROVIDER_OPENAI = "openai"
_PROVIDER_DEEPSEEK = "deepseek"
_PROVIDER_GEMINI = "gemini"

_GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

#: Claude 4.7+ and Claude 5.x models reject non-default ``temperature`` with HTTP 400
#: and use ``output_config={"effort": ...}`` instead.
_CLAUDE_OMIT_TEMPERATURE_RE = re.compile(
    r"^claude-[a-z]+-(?:4-[789]|5)(?:$|[-.])", re.IGNORECASE
)


def should_omit_temperature(
    model: str,
    *,
    provider: str = "",
    omit_temperature: bool | None = None,
) -> bool:
    """Return True when ``temperature`` must be omitted for this model/provider."""
    if omit_temperature is not None:
        return bool(omit_temperature)
    if str(provider or "").lower() == _PROVIDER_ANTHROPIC and _CLAUDE_OMIT_TEMPERATURE_RE.match(
        str(model or "").strip()
    ):
        return True
    return False

#: Stop/finish reasons that mean "the model ran out of room". OpenAI and
#: DeepSeek spell it 'length'; Anthropic and MiniMax spell it 'max_tokens'.
_TRUNCATION_STOP_REASONS = frozenset({"length", "max_tokens", "MAX_TOKENS"})

#: Prefix used on the ctx.errors entry a truncation writes, so a reader
#: (and a grep) can tell this class of failure from every other one.
TRUNCATION_ERROR_PREFIX = "TRUNCATED LLM RESPONSE"

#: Prefix used on the log entry written when a later complete response
#: supersedes an earlier truncation. Phase 1d §1: a truncation that was
#: replaced by a successful retry is logged and does not block.
TRUNCATION_REPLACED_LOG_PREFIX = "TRUNCATION REPLACED BY RETRY"


class TruncatedResponseError(RuntimeError):
    """A provider stopped because it hit the token ceiling.

    The partial text is kept on :attr:'partial_text' and is usually worth
    something -- the Writer's recovery path turns a cut-off manuscript into
    the body it did write, rather than an empty paper. Callers that can
    recover should catch this and read that attribute; callers that cannot
    should let it propagate, because a truncated JSON object or a
    half-written table is not an answer.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str,
        max_tokens: int,
        stop_reason: str,
        partial_text: str,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.stop_reason = stop_reason
        self.partial_text = partial_text


def extract_stop_reason(response: Any, choice: Any = None) -> str | None:
    """Return a provider stop/finish reason as a plain string, else None.

    The two SDK families disagree about where the field lives (OpenAI and
    DeepSeek put 'finish_reason' on the choice, Anthropic and MiniMax put
    'stop_reason' on the message), and a test double may model neither.
    Anything that is not a str is treated as *unknown* rather than
    coerced, so a MagicMock attribute cannot impersonate a truncation.
    """
    for obj in (choice, response):
        if obj is None:
            continue
        for attribute in ("finish_reason", "stop_reason"):
            value = getattr(obj, attribute, None)
            if isinstance(value, str):
                return value
    return None


def is_truncated(reason: str | None) -> bool:
    """True when a stop reason means the answer was cut off."""
    return isinstance(reason, str) and reason in _TRUNCATION_STOP_REASONS


def parse_llm_json(text: str) -> dict:
    """Strip markdown code fences and parse JSON."""
    text = re.sub(r"^```(?:json)?\s*\n?", "", text.strip(), flags=re.MULTILINE)
    text = re.sub(r"\n?```\s*$", "", text.strip(), flags=re.MULTILINE)
    return json.loads(text)


def load_prompt(
    agent_name: str,
    config: dict,
    task_type: str | None = None,
    *,
    dataset: str | None = None,
) -> dict:
    """Load agent prompt YAML, optionally selecting a task-type-keyed file.

    File selection (Phase 3b.4 / B2-B4):
      - When ``task_type`` is provided, prefer
        ``{agent_prompts}/{agent_name}_{task_type}.yaml`` if it exists.
        Validate ``task_type`` against the registered TaskTemplates
        first, so an unknown task type fails loudly here rather than
        silently falling through to the default file.
      - Fall back to ``{agent_name}.yaml`` (the V1 prediction default).
      - Returns empty dict if neither file exists.

    The fallback intentionally lets task types without a dedicated
    override file (today: prediction) continue to use the unmodified
    V1 prompt. Causal_soo gets ``problem_formulator_causal_soo.yaml``,
    ``analyst_causal_soo.yaml``, and ``writer_causal_soo.yaml`` —
    additive, not destructive, per the Option-A unblock contract.
    """
    prompts_dir = config["paths"]["agent_prompts"]
    loaded_path: str | None = None
    data: Any = None

    if task_type is not None:
        from src.task_template import _TASK_REGISTRY  # local import to avoid cycle

        if task_type not in _TASK_REGISTRY:
            raise ValueError(
                f"load_prompt: unknown task_type {task_type!r}. "
                f"Registered: {sorted(_TASK_REGISTRY.keys())}"
            )
        override_path = os.path.join(
            prompts_dir, f"{agent_name}_{task_type}.yaml"
        )
        if os.path.exists(override_path):
            with open(override_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            loaded_path = override_path

    if loaded_path is None:
        path = os.path.join(prompts_dir, f"{agent_name}.yaml")
        try:
            # encoding="utf-8" is load-bearing: prompt YAMLs contain em dashes
            # and typographic quotes; without it, Windows (cp1252) silently
            # mojibakes every non-ASCII character in every rendered prompt
            # (found in V2.1 Phase 3b.23 rendered-prompt verification).
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            loaded_path = path
        except FileNotFoundError:
            return {}

    if isinstance(data, dict) and isinstance(data.get("system_prompt"), str):
        data["system_prompt"] = dataset_texts.substitute(
            "prompt:" + os.path.basename(loaded_path),
            data["system_prompt"],
            dataset,
        )
    return data


#: Media types DeepSeek and OpenAI accept as inline image parts.
_IMAGE_MEDIA = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

#: Roughly 5 MB of base64 per image is the practical ceiling; an
#: analysis figure at 150 dpi is far below it.
_MAX_IMAGE_BYTES = 4_000_000


def _image_content_part(path: str) -> dict | None:
    """Encode a local image as an OpenAI-style ``image_url`` part.

    Returns ``None`` -- never a silent empty part -- when the file is
    missing, too large, or of a type the API does not take, and warns,
    so a caller that believed it was checking a figure finds out it was
    not.
    """
    ext = os.path.splitext(path)[1].lower()
    media = _IMAGE_MEDIA.get(ext)
    if media is None:
        warnings.warn(f"not an image type the API accepts: {path}", RuntimeWarning, stacklevel=2)
        return None
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as exc:
        warnings.warn(f"could not read image {path}: {exc}", RuntimeWarning, stacklevel=2)
        return None
    if len(raw) > _MAX_IMAGE_BYTES:
        warnings.warn(
            f"image {path} is {len(raw)} bytes, above the {_MAX_IMAGE_BYTES} "
            "ceiling; not sent",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    import base64

    b64 = base64.b64encode(raw).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{b64}"}}


def _anthropic_image_part(path: str) -> dict | None:
    """Encode a local image as an Anthropic Messages API base64 image block.

    Returns ``None`` with a ``RuntimeWarning`` on unsupported extension,
    unreadable file, or payload above ``_MAX_IMAGE_BYTES``.
    """
    ext = os.path.splitext(path)[1].lower()
    media = _IMAGE_MEDIA.get(ext)
    if media is None:
        warnings.warn(f"not an image type the API accepts: {path}", RuntimeWarning, stacklevel=2)
        return None
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as exc:
        warnings.warn(f"could not read image {path}: {exc}", RuntimeWarning, stacklevel=2)
        return None
    if len(raw) > _MAX_IMAGE_BYTES:
        warnings.warn(
            f"image {path} is {len(raw)} bytes, above the {_MAX_IMAGE_BYTES} "
            "ceiling; not sent",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    import base64

    b64 = base64.b64encode(raw).decode("ascii")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media,
            "data": b64,
        },
    }


class BaseAgent(ABC):
    def __init__(
        self,
        context: Any,
        agent_name: str,
        config: dict,
        executor: Any = None,
        task_template: Any = None,
        dataset_adapter: Any = None,
        skills: list[Skill] | None = None,
    ) -> None:
        self.ctx = context
        self.agent_name = agent_name
        self.config = config
        self.model: str = ""  # set below after provider is determined
        # V2.0 skill injection: orchestrator overwrites this attribute per
        # stage with the result of SkillRegistry.match_and_compose(...).
        # When None or [], the {{SKILLS}} placeholder (if present) is
        # removed; when the placeholder is absent the prompt is unchanged.
        self.skills: list[Skill] | None = skills

        # Task template and dataset adapter (auto-create from context if not provided)
        if task_template is None:
            from src.task_template import create_task_template
            task_template = create_task_template(
                getattr(context, "task_type", "prediction")
            )
        if dataset_adapter is None:
            from src.dataset_adapter import create_dataset_adapter
            dataset_adapter = create_dataset_adapter(context.dataset_name)
        self.task_template = task_template
        self.dataset_adapter = dataset_adapter

        prompt_data = load_prompt(
            agent_name.lower().replace(" ", "_"),
            config,
            task_type=self.task_template.get_name(),
            dataset=getattr(context, "dataset_name", None),
        )
        self.system_prompt: str = prompt_data.get(
            "system_prompt",
            f"You are the {agent_name} agent for EDM-ARS.",
        )
        self.temperature: float = prompt_data.get(
            "temperature", self._default_temperature()
        )
        self.max_tokens: int = prompt_data.get("max_tokens", 8192)

        # Phase 3b.10 / §10.1.3: per-stage provider resolution.
        # Falls back to the legacy single-provider schema when no
        # per_stage_providers override exists for this agent_key, so
        # existing configs (3b.5 / 3b.7 / 3b.9) keep working unchanged.
        from src.agents.provider_resolver import resolve_provider_for_stage

        agent_key = agent_name.lower().replace(" ", "_")
        provider_cfg = resolve_provider_for_stage(agent_key, config)
        provider = provider_cfg.name
        self._provider: str = provider
        self._provider_cfg = provider_cfg
        self._effort: str | None = provider_cfg.effort
        self._thinking: str | None = provider_cfg.thinking
        # Annotated as Any because the concrete type varies by provider
        # (anthropic.Anthropic for anthropic+minimax; openai.OpenAI for openai/deepseek/gemini).
        self.client: Any
        if provider == "minimax":
            api_key = os.environ.get("MINIMAX_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "provider 'minimax' selected but MINIMAX_API_KEY is not set. "
                    "Add it to a .env file or export it in your shell."
                )
            base_url = provider_cfg.base_url or os.environ.get(
                "MINIMAX_BASE_URL", "https://api.minimax.io/anthropic"
            )
            self.model = provider_cfg.model or "MiniMax-M2.5"
            self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url)
        elif provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "provider 'openai' selected but OPENAI_API_KEY is not set. "
                    "Add it to a .env file or export it in your shell."
                )
            try:
                import openai  # type: ignore[import-not-found]
            except ImportError as exc:
                raise EnvironmentError(
                    "provider 'openai' selected but the openai SDK is not "
                    "installed. Install it with: pip install openai"
                ) from exc
            base_url = provider_cfg.base_url or os.environ.get("OPENAI_BASE_URL")
            self.model = provider_cfg.model or "gpt-4o"
            client_kwargs: dict[str, Any] = {"api_key": api_key}
            if base_url:
                client_kwargs["base_url"] = base_url
            self.client = openai.OpenAI(**client_kwargs)
        elif provider == "deepseek":
            # Phase 3b.10.5: DeepSeek-V4-Pro provider integration.
            # API is OpenAI-compatible at https://api.deepseek.com.
            # Replaces MiniMax as the project default per the project
            # instruction. The MiniMax branch (above) is retained for
            # backward-compat with 3b.5 / 3b.7 / 3b.9 run artifacts and
            # any pinned config that still references it.
            api_key = os.environ.get("DEEPSEEK_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "provider 'deepseek' selected but DEEPSEEK_API_KEY is "
                    "not set. Add it to a .env file or export it in your shell."
                )
            try:
                import openai  # type: ignore[import-not-found]
            except ImportError as exc:
                raise EnvironmentError(
                    "provider 'deepseek' selected but the openai SDK is "
                    "not installed (DeepSeek uses the OpenAI-compatible "
                    "endpoint). Install it with: pip install openai"
                ) from exc
            base_url = provider_cfg.base_url or os.environ.get(
                "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
            )
            self.model = provider_cfg.model or "deepseek-flash"
            self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        elif provider == "gemini":
            # V7 M1.1: Gemini via Google's OpenAI-compatible endpoint
            # (zero extra SDK dependencies; reads GEMINI_API_KEY).
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "provider 'gemini' selected but GEMINI_API_KEY is "
                    "not set. Add it to a .env file or export it in your shell."
                )
            try:
                import openai  # type: ignore[import-not-found]
            except ImportError as exc:
                raise EnvironmentError(
                    "provider 'gemini' selected but the openai SDK is "
                    "not installed (Gemini uses the OpenAI-compatible "
                    "endpoint). Install it with: pip install openai"
                ) from exc
            base_url = provider_cfg.base_url or os.environ.get(
                "GEMINI_BASE_URL", _GEMINI_DEFAULT_BASE_URL
            )
            self.model = provider_cfg.model or "gemini-2.5-flash"
            self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        else:
            from src.claude_cli_backend import ClaudeBackendConfig, resolve_claude_backend

            self._claude_backend: str = resolve_claude_backend(config)
            self.model = provider_cfg.model or config.get("models", {}).get(agent_key, "")
            if self._claude_backend == "cli":
                # Validate CLI backend configuration safeguards upfront (e.g. allow_paid_fallback=False)
                self._claude_cli_cfg = ClaudeBackendConfig.from_env(
                    config,
                    backend="cli",
                    unsupported_param_policy="warn",
                )
                self.client = None
            else:
                api_key = os.environ.get("ANTHROPIC_API_KEY")
                if not api_key:
                    raise EnvironmentError(
                        "ANTHROPIC_API_KEY environment variable is not set. "
                        "Export it before running the pipeline: "
                        "export ANTHROPIC_API_KEY=sk-ant-... (or set CLAUDE_BACKEND=cli)"
                    )
                anthropic_kwargs: dict[str, Any] = {"api_key": api_key}
                if provider_cfg.base_url:
                    anthropic_kwargs["base_url"] = provider_cfg.base_url
                self.client = anthropic.Anthropic(**anthropic_kwargs)

        # Phase 3b.10 / §10.2: per-stage max_tokens resolution.
        # Stash the resolved value as a default; per-call max_tokens
        # passed into call_llm() still wins. Fallback chain:
        #   1. per_stage_max_tokens[agent_key] (3b.10 schema)
        #   2. config.default_max_tokens (3b.10 schema)
        #   3. prompt_data.max_tokens (existing per-prompt YAML default)
        #   4. 8192 (BaseAgent legacy default)
        from src.agents.provider_resolver import resolve_max_tokens_for_stage

        prompt_max = prompt_data.get("max_tokens", 8192)
        resolved_max = resolve_max_tokens_for_stage(
            agent_key, config, fallback=prompt_max
        )
        self.max_tokens = resolved_max

        if executor is not None:
            self._executor = executor
        else:
            from src.sandbox import create_executor
            self._executor = create_executor(config)

    def render_system_prompt(self) -> str:
        """Return the system prompt with the {{SKILLS}} placeholder resolved.

        Behavior:
          - If the prompt has no `{{SKILLS}}` placeholder: return the prompt
            unchanged. This is the backward-compat path during the V2.0
            rollout — pre-Phase-2c agent prompts that have not been slimmed
            still work.
          - If the placeholder is present and ``self.skills`` is None or
            empty: replace the placeholder with an empty string so it
            never leaks into the LLM input.
          - If the placeholder is present and ``self.skills`` is non-empty:
            splice in the formatted skill content via
            ``format_skills_for_prompt``.
        """
        if _SKILLS_PLACEHOLDER not in self.system_prompt:
            return self.system_prompt
        if not self.skills:
            return self.system_prompt.replace(_SKILLS_PLACEHOLDER, "")
        budget = self._stage_skill_budget()
        v7_cfg = (getattr(self, "config", None) or {}).get("v7") or {}
        cl_cfg = v7_cfg.get("claim_ledger") if isinstance(v7_cfg.get("claim_ledger"), dict) else {}
        v7_lean = bool(v7_cfg.get("enabled") and cl_cfg.get("enabled") and cl_cfg.get("lean_skills", True))
        if v7_lean and budget is not None:
            skills_block = format_skills_for_prompt(
                self.skills,
                max_chars=budget,
                mandatory_chars_unlimited=False,
                max_total_chars=budget,
            ).rstrip()
        else:
            skills_block = format_skills_for_prompt(
                self.skills, max_total_chars=budget
            ).rstrip()
        return self.system_prompt.replace(_SKILLS_PLACEHOLDER, skills_block)

    def _stage_skill_budget(self) -> int | None:
        """Character budget for this stage's injected skill block.

        Audit issue 10: mandatory skills bypass both the per-layer cap and
        the per-tier size budget, so there was no per-stage ceiling at all
        -- six of the thirty shipped stage x task combinations render over
        100,000 characters of system prompt (max 140,985).

        Read from config:

            skills:
              max_chars_per_stage:
                default: 120000
                Analyst: 90000

        Absent config keeps the previous behaviour exactly (no budget), so
        an old config_snapshot.yaml still runs. Exceeding the budget is
        reported in the prompt and in the run log, never repaired by
        dropping a rule (see src/skills/composer.py).
        """
        cfg = (self.config or {}).get("skills") or {}
        block = cfg.get("max_chars_per_stage")
        if block is None:
            return None
        if isinstance(block, int):
            return block
        if not isinstance(block, dict):
            return None
        value = block.get(self.agent_name) or block.get("default")
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _default_temperature(self) -> float:
        temps = {
            "problem_formulator": 0.7,
            "data_engineer": 0.0,
            "analyst": 0.0,
            "critic": 0.0,
            "writer": 0.3,
        }
        return temps.get(self.agent_name.lower().replace(" ", "_"), 0.0)

    def _capture_prompt_dir(self) -> str | None:
        """Return the directory to dump rendered_prompt + response_raw for
        the current agent + revision cycle, creating it if needed.

        Returns ``None`` when no output_dir is available (e.g., unit tests
        that don't construct a real run directory) — capture is silently
        skipped in that case to keep tests fast.

        Phase 3b.7 / sub-phase A.2 instrumentation. Layout:

            {output_dir}/prompts/{agent_name}/cycle_{N}/

        The agent_name is normalized to lowercase + underscored. The cycle
        number is taken from ``ctx.revision_cycle`` when present; defaults
        to 0 for the initial pass.
        """
        output_dir = getattr(self.ctx, "output_dir", None)
        if not output_dir:
            return None
        agent_slug = self.agent_name.lower().replace(" ", "_")
        cycle = int(getattr(self.ctx, "revision_cycle", 0) or 0)
        capture_dir = os.path.join(
            output_dir, "prompts", agent_slug, f"cycle_{cycle}"
        )
        try:
            os.makedirs(capture_dir, exist_ok=True)
        except OSError:
            return None
        return capture_dir

    def _write_prompt_capture(
        self, capture_dir: str, rendered_system_prompt: str, user_message: str
    ) -> None:
        """Dump the rendered prompt before the LLM call (additive; failures
        are non-fatal so the LLM call still proceeds)."""
        try:
            path = os.path.join(capture_dir, "rendered_prompt.txt")
            # If the file already exists for this (agent, cycle) — i.e., the
            # agent is making a SECOND call within the same cycle (e.g.,
            # multi-branch PF, retry, etc.) — append rather than clobber.
            mode = "a" if os.path.exists(path) else "w"
            with open(path, mode, encoding="utf-8") as f:
                if mode == "a":
                    f.write("\n\n--- additional call within same cycle ---\n\n")
                f.write("=== SYSTEM PROMPT ===\n")
                f.write(rendered_system_prompt)
                f.write("\n\n=== USER MESSAGE ===\n")
                f.write(user_message)
                f.write("\n")
        except OSError:
            # Capture is best-effort. Never break the LLM call on disk-IO.
            pass

    def _write_response_capture(self, capture_dir: str, response_text: str) -> None:
        try:
            path = os.path.join(capture_dir, "response_raw.txt")
            mode = "a" if os.path.exists(path) else "w"
            with open(path, mode, encoding="utf-8") as f:
                if mode == "a":
                    f.write("\n\n--- additional response within same cycle ---\n\n")
                f.write(response_text)
                f.write("\n")
        except OSError:
            pass

    def _meter(self, response: Any) -> None:
        """Record measured token usage for one LLM call (K1).

        Every provider path funnels through here so the run's
        ``token_usage.jsonl`` has one row per call with prompt,
        completion and cached-input counts kept SEPARATE — they are
        priced differently, and the old summed ``tokens_used`` could not
        be turned into a defensible dollar figure.

        Best-effort by contract: a provider that omits usage, or a disk
        that refuses the write, must never fail the call.
        """
        try:
            usage = extract_usage(
                response, self.agent_name, self.model, self._provider
            )
            usage.timestamp = datetime.utcnow().isoformat()
            usage.stage = getattr(self.ctx, "current_state", None) and str(
                getattr(self.ctx, "current_state")
            )
            record_usage(getattr(self.ctx, "output_dir", None), usage)
            self.ctx.log.append(
                {
                    "timestamp": usage.timestamp,
                    "agent": self.agent_name,
                    # Legacy key: orchestrator sums it for its total.
                    "tokens_used": usage.total_tokens,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "cached_prompt_tokens": usage.cached_prompt_tokens,
                    "cache_creation_tokens": usage.cache_creation_tokens,
                    "provider": self._provider,
                    "model": self.model,
                }
            )
            guard = getattr(self.ctx, "run_guard", None)
            if guard is not None:
                guard.observe(usage)
        except Exception:  # noqa: BLE001 — metering is never fatal
            pass

    def _meter_cli(self, cli_result: Any) -> None:
        """Record measured token usage for a subscription Claude Code CLI call."""
        try:
            from datetime import UTC
            from src.cost import TokenUsage

            meta = cli_result.metadata
            usage = TokenUsage(
                agent=self.agent_name,
                model=meta.actual_model or self.model,
                provider=self._provider,
                prompt_tokens=meta.total_prompt_tokens,
                completion_tokens=meta.output_tokens,
                cached_prompt_tokens=meta.cache_read_input_tokens,
                cache_creation_tokens=meta.cache_creation_input_tokens,
                stage=getattr(self.ctx, "current_state", None)
                and str(getattr(self.ctx, "current_state")),
                timestamp=datetime.now(UTC).isoformat(),
                backend="cli",
                billing_mode="subscription_included",
                estimated_api_equivalent_cost_usd=meta.estimated_api_equivalent_cost_usd,
                request_id=meta.request_id,
                claude_code_version=meta.claude_code_version,
            )
            record_usage(getattr(self.ctx, "output_dir", None), usage)
            self.ctx.log.append(
                {
                    "timestamp": usage.timestamp,
                    "agent": self.agent_name,
                    "tokens_used": usage.total_tokens,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "cached_prompt_tokens": usage.cached_prompt_tokens,
                    "cache_creation_tokens": usage.cache_creation_tokens,
                    "provider": self._provider,
                    "model": usage.model,
                    "backend": "cli",
                    "billing_mode": "subscription_included",
                    "estimated_api_equivalent_cost_usd": meta.estimated_api_equivalent_cost_usd,
                }
            )
            guard = getattr(self.ctx, "run_guard", None)
            if guard is not None:
                guard.observe(usage)
        except Exception:  # noqa: BLE001 — metering is never fatal
            pass
    def _truncation_records(self) -> list:
        """The run per-call truncation ledger (Phase 1d section 1).

        Created lazily, so a test double (or a checkpoint from before this
        field existed) cannot turn a provider truncation into an
        AttributeError. An empty list means no truncation happened.
        """
        records = getattr(self.ctx, "truncation_records", None)
        if records is None:
            records = []
            try:
                self.ctx.truncation_records = records
            except Exception:  # noqa: BLE001 - a ledger is never worth a crash
                return []
        return records

    def _record_truncation(
        self,
        text: str,
        stop_reason: str | None,
        max_tokens: int,
        on_truncation: str,
    ) -> dict | None:
        """Append one truncation record and return it.

        The record carries what the release decision needs and nothing it
        would have to infer: which call it was, whether the partial text was
        used, and whether a later complete response replaced it. Used starts
        True because both policies hand the partial text to a caller:
        record returns it, raise puts it in the exception for a caller that
        deliberately recovers it. A later complete response from the same
        agent flips a record-policy entry to replaced; a raise-policy entry
        is never flipped because its consumer asked for the partial text.
        """
        try:
            records = self._truncation_records()
            record = {
                "record_id": self.agent_name + "-" + str(len(records) + 1),
                "call_index": len(records) + 1,
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "stage": str(getattr(self.ctx, "current_state", "") or ""),
                "provider": self._provider,
                "model": self.model,
                "stop_reason": stop_reason,
                "max_tokens": max_tokens,
                "chars": len(text or ""),
                "policy": on_truncation,
                "used": True,
                "disposition": "truncated_output_used",
                "retried": False,
                "replaced_by_retry": False,
                "replaced_at": None,
            }
            records.append(record)
            return record
        except Exception:  # noqa: BLE001 - the ctx.errors entry still lands
            return None
    def _note_completed_response(self, stop_reason: str | None) -> None:
        """Mark this agent earlier record-policy truncations as replaced.

        Called after a response the provider reported as complete. The
        granularity is the agent: a truncated response followed by a
        successful response from the same agent is the retry case Phase 1d
        section 1 approved as non-blocking. A raise-policy truncation is
        never replaced -- its caller consumed the partial text deliberately
        (the Writer recovery path).
        """
        if stop_reason is None or is_truncated(stop_reason):
            return
        try:
            records = self._truncation_records()
        except Exception:  # noqa: BLE001
            return
        replaced: list[dict] = []
        for record in records:
            if (
                record.get("agent") != self.agent_name
                or record.get("policy") != "record"
                or record.get("replaced_by_retry")
                or not record.get("used")
            ):
                continue
            record["used"] = False
            record["disposition"] = "truncated_output_replaced"
            record["retried"] = True
            record["replaced_by_retry"] = True
            record["replaced_at"] = datetime.utcnow().isoformat()
            record["replaced_by_stop_reason"] = stop_reason
            replaced.append(record)
        if replaced:
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        TRUNCATION_REPLACED_LOG_PREFIX
                        + " (truncated_output_replaced): "
                        + str(len(replaced))
                        + " truncated response(s) from this agent were "
                        "replaced by a successful retry "
                        "(stop_reason="
                        + repr(stop_reason)
                        + "). The replaced content was not used, so it is "
                        "logged but does not block the release."
                    ),
                }
            )
    def _guard_truncation(
        self,
        text: str,
        stop_reason: str | None,
        max_tokens: int,
        on_truncation: str,
    ) -> None:
        """Record (and optionally raise on) a response cut off at the ceiling.

        The record is written before the raise so a caller that catches the
        exception does not have to reproduce it, and so an uncaught one
        still leaves the reason in the run's own error list.
        """
        if not is_truncated(stop_reason):
            return
        self._record_truncation(text, stop_reason, max_tokens, on_truncation)
        message = (
            f"{TRUNCATION_ERROR_PREFIX}: {self._provider} model {self.model} "
            f"stopped at the {max_tokens}-token ceiling after {len(text)} "
            f"chars (stop_reason={stop_reason!r}). The output is incomplete "
            "and must not be treated as a complete answer. Raise the"
            " stage budget (per_stage_max_tokens / agent_prompts max_tokens)"
            " or split the request."
        )
        self.ctx.log.append(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": message,
            }
        )
        self.ctx.errors.append(message)
        if on_truncation == "raise":
            raise TruncatedResponseError(
                message,
                provider=self._provider,
                model=self.model,
                max_tokens=max_tokens,
                stop_reason=stop_reason or "",
                partial_text=text,
            )

    def _anthropic_caching_enabled(self) -> bool:
        """True when Anthropic ephemeral prompt-cache breakpoints should be emitted."""
        if self._provider != _PROVIDER_ANTHROPIC:
            return False
        anthropic_cfg = (self.config or {}).get("anthropic")
        if isinstance(anthropic_cfg, dict) and anthropic_cfg.get("prompt_caching") is False:
            return False
        return True

    def call_llm(
        self,
        user_message: str,
        max_tokens: int | None = None,
        temperature_override: float | None = None,
        image_paths: list[str] | None = None,
        on_truncation: str = "record",
        cache_prefix: str | None = None,
        effort_override: str | None = None,
    ) -> str:
        """Call the configured model.

        ``image_paths`` attaches local images as content parts on providers
        that support them (``openai``, ``deepseek``, ``gemini``, ``anthropic``);
        anywhere else they are dropped with a warning rather than silently,
        because a vision check that quietly became a text check would report
        on figures it never saw.

        ``cache_prefix`` supplies a run-constant leading user block. On
        Anthropic (when prompt caching is enabled), it is emitted with
        ``cache_control: {"type": "ephemeral"}`` followed by ``user_message``
        as the dynamic suffix. On other providers it is concatenated before
        ``user_message`` with ``\\n\\n``.

        ``effort_override`` optionally overrides ``output_config={"effort": ...}``
        for Anthropic calls.

        ``on_truncation`` decides what happens when the provider reports that it
        stopped at the token ceiling:

        * ``"record"`` (default) -- write a precise entry to ``ctx.errors`` and
          return the partial text, which is what every caller used to get,
          except that the run now knows it happened.
        * ``"raise"`` -- raise :class:`TruncatedResponseError` (still after
          recording). The Writer opts into this because it has a real
          recovery path and needs the partial text; every other caller
          would only parse a truncation as if it were an answer.

        Before this existed, no call in the repository read a stop reason at
        all, and a 287-byte manuscript cut off at the 16,000-token ceiling
        shipped as COMPLETED.
        """
        if on_truncation not in ("record", "raise"):
            raise ValueError(
                f"on_truncation must be 'record' or 'raise', got {on_truncation!r}"
            )
        # Phase 1j T3: the per-run guard runs before every LLM call.  It
        # raises RunGuardStop (a BaseException), which the broad
        # except-Exception handlers around stages cannot swallow, so a
        # budget stop is never reclassified as a recoverable stage failure.
        guard = getattr(self.ctx, "run_guard", None)
        if guard is not None:
            guard.before_call(
                stage=str(getattr(self.ctx, "current_state", "") or ""),
                agent=self.agent_name,
            )
        max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        temperature = temperature_override if temperature_override is not None else self.temperature
        # Resolve {{SKILLS}} placeholder against the orchestrator-supplied
        # skill list once per call. This is a no-op for prompts without
        # the placeholder.
        rendered_system_prompt = self.render_system_prompt()
        full_user_text = (
            f"{cache_prefix}\n\n{user_message}"
            if (cache_prefix and user_message)
            else (cache_prefix if cache_prefix else user_message)
        )
        # Phase 3b.7 / A.2: dump the rendered prompt to disk so 3b.7's
        # report can cite exact prompt content per stage. Best-effort —
        # any failure (disk full, helper raised, etc.) is swallowed so
        # the LLM call continues unimpeded.
        capture_dir = None
        try:
            capture_dir = self._capture_prompt_dir()
            if capture_dir is not None:
                self._write_prompt_capture(
                    capture_dir, rendered_system_prompt, full_user_text
                )
        except Exception:
            capture_dir = None
        # Retry on rate-limit (429) and Anthropic overload (529): backoff up to 3 attempts
        max_attempts = 3
        # One content payload, built once. A list of parts for the
        # OpenAI-compatible providers when images are attached; the bare
        # string otherwise, so every existing call is byte-identical.
        user_content: Any = full_user_text
        anthropic_image_parts: list[dict] = []
        if image_paths:
            if self._provider in (_PROVIDER_OPENAI, _PROVIDER_DEEPSEEK, _PROVIDER_GEMINI):
                parts: list[dict] = [{"type": "text", "text": full_user_text}]
                for path in image_paths:
                    part = _image_content_part(path)
                    if part is not None:
                        parts.append(part)
                if len(parts) > 1:
                    user_content = parts
            elif self._provider == _PROVIDER_ANTHROPIC:
                for path in image_paths:
                    part = _anthropic_image_part(path)
                    if part is not None:
                        anthropic_image_parts.append(part)
            else:
                warnings.warn(
                    f"{len(image_paths)} image(s) were passed to call_llm but "
                    f"provider {self._provider!r} has no image path here; they "
                    "were NOT sent. Anything the caller concludes about those "
                    "figures is about text alone.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        for attempt in range(max_attempts):
            try:
                if self._provider == _PROVIDER_OPENAI:
                    # OpenAI Chat Completions path. We don't use streaming
                    # here because OpenAI's SDK has a generous default
                    # request timeout and the response sizes are typical
                    # of EDM agent outputs.
                    #
                    # Use `max_completion_tokens` (not `max_tokens`) — the
                    # GPT-5 family rejects `max_tokens` outright, while
                    # gpt-4o accepts both. So `max_completion_tokens` is
                    # the cross-model-compatible spelling.
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": rendered_system_prompt},
                            {"role": "user", "content": user_content},
                        ],
                        max_completion_tokens=max_tokens,
                        temperature=temperature,
                    )
                    full_text = response.choices[0].message.content or ""
                    self._meter(response)
                    stop_reason = extract_stop_reason(
                        response,
                        response.choices[0] if response.choices else None,
                    )
                    self._guard_truncation(
                        full_text, stop_reason, max_tokens, on_truncation
                    )
                    self._note_completed_response(stop_reason)
                    if capture_dir is not None:
                        try:
                            self._write_response_capture(capture_dir, full_text)
                        except Exception:
                            pass
                    return full_text

                if self._provider == _PROVIDER_DEEPSEEK:
                    # Phase 3b.10.5: DeepSeek-V4-Pro path. Uses the openai
                    # SDK against DeepSeek's OpenAI-compatible endpoint.
                    #
                    # Thinking mode is DISABLED by default. DeepSeek-V4-Pro
                    # ships with thinking enabled; the same thinking-block
                    # overhead pattern that caused F-3b9-ANALYST-CODEGEN-
                    # CRASH and F-3b9-WRITER-ONLY-BIBTEX under MiniMax-M2.7
                    # would recur. Thinking can be re-enabled per-stage in
                    # the future via a config.per_stage_providers.<stage>
                    # .extra block; not implemented in 3b.10.5 (premature
                    # until 3b.11 surfaces evidence that thinking helps).
                    #
                    # DeepSeek's OpenAI compat accepts max_tokens (the
                    # standard parameter shown in their docs). Using
                    # max_tokens here rather than max_completion_tokens
                    # because DeepSeek isn't a GPT-5-family model.
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": rendered_system_prompt},
                            {"role": "user", "content": user_content},
                        ],
                        max_tokens=max_tokens,
                        temperature=temperature,
                        extra_body={"thinking": {"type": "disabled"}},
                    )
                    full_text = response.choices[0].message.content or ""
                    self._meter(response)
                    stop_reason = extract_stop_reason(
                        response,
                        response.choices[0] if response.choices else None,
                    )
                    self._guard_truncation(
                        full_text, stop_reason, max_tokens, on_truncation
                    )
                    self._note_completed_response(stop_reason)
                    if capture_dir is not None:
                        try:
                            self._write_response_capture(capture_dir, full_text)
                        except Exception:
                            pass
                    return full_text

                if self._provider == _PROVIDER_GEMINI:
                    # V7 M1.1: Gemini via Google's OpenAI-compatible endpoint.
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": rendered_system_prompt},
                            {"role": "user", "content": user_content},
                        ],
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    full_text = response.choices[0].message.content or ""
                    self._meter(response)
                    stop_reason = extract_stop_reason(
                        response,
                        response.choices[0] if response.choices else None,
                    )
                    self._guard_truncation(
                        full_text, stop_reason, max_tokens, on_truncation
                    )
                    self._note_completed_response(stop_reason)
                    if capture_dir is not None:
                        try:
                            self._write_response_capture(capture_dir, full_text)
                        except Exception:
                            pass
                    return full_text

                if (
                    self._provider == _PROVIDER_ANTHROPIC
                    and getattr(self, "_claude_backend", "api") == "cli"
                ):
                    from src.claude_cli_backend import call_claude_detailed

                    effort = (
                        effort_override
                        if effort_override is not None
                        else getattr(self, "_effort", None)
                    )
                    output_dir_val = getattr(self.ctx, "output_dir", None)
                    cli_log_path = (
                        os.path.join(output_dir_val, "claude_cli_metadata.jsonl")
                        if output_dir_val
                        else None
                    )
                    cli_res = call_claude_detailed(
                        prompt=full_user_text,
                        model=self.model or "claude-sonnet-5-5",
                        system_prompt=rendered_system_prompt,
                        backend="cli",
                        config=self.config,
                        effort=effort,
                        temperature=(
                            None
                            if should_omit_temperature(
                                self.model,
                                provider=self._provider,
                                omit_temperature=getattr(
                                    getattr(self, "_provider_cfg", None),
                                    "omit_temperature",
                                    None,
                                ),
                            )
                            else temperature
                        ),
                        max_tokens=max_tokens,
                        image_paths=image_paths,
                        unsupported_param_policy="warn",
                        log_path=cli_log_path,
                    )
                    full_text = cli_res.text
                    self._meter_cli(cli_res)
                    stop_reason = cli_res.stop_reason
                    self._guard_truncation(
                        full_text, stop_reason, max_tokens, on_truncation
                    )
                    self._note_completed_response(stop_reason)
                    if capture_dir is not None:
                        try:
                            self._write_response_capture(capture_dir, full_text)
                        except Exception:
                            pass
                    return full_text

                # Anthropic / MiniMax (Anthropic-SDK-compatible) path.
                # Use streaming to avoid SDK timeout on large responses
                # (> 10 min non-streaming limit).
                use_caching = self._anthropic_caching_enabled()
                if use_caching and rendered_system_prompt:
                    system_payload: Any = [
                        {
                            "type": "text",
                            "text": rendered_system_prompt,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ]
                else:
                    system_payload = rendered_system_prompt

                if use_caching and cache_prefix:
                    anthropic_blocks: list[dict[str, Any]] = [
                        {
                            "type": "text",
                            "text": cache_prefix,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ]
                    if user_message:
                        anthropic_blocks.append({"type": "text", "text": user_message})
                    anthropic_blocks.extend(anthropic_image_parts)
                    anthropic_user_content: Any = anthropic_blocks
                elif anthropic_image_parts:
                    anthropic_user_content = [
                        {"type": "text", "text": full_user_text},
                        *anthropic_image_parts,
                    ]
                else:
                    anthropic_user_content = full_user_text

                stream_kwargs: dict[str, Any] = {
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "system": system_payload,
                    "messages": [{"role": "user", "content": anthropic_user_content}],
                }
                provider_cfg = getattr(self, "_provider_cfg", None)
                omit_temp_cfg = getattr(provider_cfg, "omit_temperature", None)
                if not should_omit_temperature(
                    self.model,
                    provider=self._provider,
                    omit_temperature=omit_temp_cfg,
                ):
                    stream_kwargs["temperature"] = temperature
                effort = (
                    effort_override
                    if effort_override is not None
                    else getattr(self, "_effort", None)
                )
                if effort and self._provider == _PROVIDER_ANTHROPIC:
                    stream_kwargs["output_config"] = {"effort": effort}
                thinking = getattr(self, "_thinking", None)
                if (
                    self._provider == _PROVIDER_ANTHROPIC
                    and not thinking
                    and "haiku-5" in (self.model or "").lower()
                    and max_tokens <= 2048
                ):
                    # V7 M1: short Haiku 5.5 calls (e.g. Finalize 800-token sentence
                    # rewrites) can exhaust max_tokens inside adaptive thinking before
                    # emitting text; auto-disable thinking on small-budget Haiku calls.
                    thinking = "disabled"
                if thinking and self._provider == _PROVIDER_ANTHROPIC:
                    stream_kwargs["thinking"] = {"type": thinking}

                with self.client.messages.stream(**stream_kwargs) as stream:
                    final_message = stream.get_final_message()
                # Phase 3b.7 / sub-phase A.1: MiniMax-M2.7 emits "thinking"
                # content blocks alongside text (similar to Anthropic
                # extended thinking). The SDK's get_final_text() raises
                # RuntimeError when thinking-only responses come back.
                # Extract the text content manually from content blocks
                # so both pure-text and thinking+text responses work.
                full_text = "".join(
                    getattr(block, "text", "") or ""
                    for block in final_message.content
                    if getattr(block, "type", None) == "text"
                )
                self._meter(final_message)
                stop_reason = extract_stop_reason(final_message)
                if stop_reason == "refusal" or (
                    not full_text and stop_reason not in (None, "end_turn", "stop", "max_tokens")
                ):
                    block_types = [
                        getattr(block, "type", None)
                        for block in (final_message.content or [])
                    ]
                    self.ctx.log.append(
                        {
                            "timestamp": datetime.utcnow().isoformat(),
                            "agent": self.agent_name,
                            "message": (
                                f"Anthropic {self.model} returned empty/refused response "
                                f"(stop_reason={stop_reason!r}, content_blocks={block_types!r}, "
                                f"text_len={len(full_text)})."
                            ),
                        }
                    )
                self._guard_truncation(
                    full_text, stop_reason, max_tokens, on_truncation
                )
                self._note_completed_response(stop_reason)
                if capture_dir is not None:
                    try:
                        self._write_response_capture(capture_dir, full_text)
                    except Exception:
                        pass
                return full_text
            except Exception as exc:
                from src.claude_cli_backend import ClaudeBackendError

                if isinstance(exc, ClaudeBackendError):
                    raise
                # Catch rate-limit (429) and Anthropic overload (529) errors
                # from either SDK and back off. We can't reference
                # openai.RateLimitError unconditionally because the openai SDK
                # may not be installed; rely on class-name + status-code
                # introspection instead.
                exc_name = type(exc).__name__
                exc_module = type(exc).__module__ or ""
                status_code = getattr(exc, "status_code", None)
                is_rate_limit = (
                    isinstance(exc, anthropic.RateLimitError)
                    or status_code == 429
                    or (exc_name == "RateLimitError" and exc_module.startswith("openai"))
                )
                is_overloaded = (
                    status_code == 529
                    or exc_name == "OverloadedError"
                    or "overloaded_error" in str(exc).lower()
                )
                if not (is_rate_limit or is_overloaded):
                    raise
                if attempt == max_attempts - 1:
                    raise
                wait_s = (15 if is_overloaded else 60) * (attempt + 1)
                kind_label = "Overloaded (529)" if is_overloaded else "Rate limit"
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            f"{kind_label} hit (attempt {attempt + 1}/{max_attempts}); "
                            f"waiting {wait_s}s before retry. ({exc})"
                        ),
                    }
                )
                time.sleep(wait_s)
        raise RuntimeError("call_llm: unreachable")

    def execute_code(self, code: str, timeout_s: int = 300) -> dict:
        """Execute generated Python code via configured executor (Docker sandbox or subprocess)."""
        return self._executor.run(
            code=code,
            output_dir=self.ctx.output_dir,
            raw_data_path=getattr(self.ctx, "raw_data_path", None),
            timeout_s=timeout_s,
        )

    def load_registry(self) -> dict:
        # Phase 1j batch 54a (site 1): the run's own registry when one is
        # active (checked once when it was activated, for this run's folder and
        # this context); with none active, the hand-written file, as before.
        registry = registry_resolver.registry_for_run(self.ctx)
        if registry is None:
            path = os.path.join(
                self.config["paths"]["data_registry"],
                "datasets",
                f"{self.ctx.dataset_name}.yaml",
            )
            with open(path, encoding="utf-8") as f:
                registry = yaml.safe_load(f) or {}
        # Phase 1i section 4.2 I19 (K26): registry loaders expose response
        # labels in one direction only (label -> code); the YAML is unchanged.
        try:
            from src import item_tables

            registry = item_tables.canonical_registry(registry)
        except Exception:  # noqa: BLE001 - a malformed bank never blocks a prompt
            pass
        return registry

    def load_task_template(self) -> dict:
        """Load the task-template YAML for this task type.

        Returns an empty dict if no task-template YAML exists for the
        current task type (Phase 3b.5 / narrow-exception #1 unblock).
        Skill bodies carry the per-task methodology via the {{SKILLS}}
        injection layer; the task-template YAML is supplementary
        guidance, not load-bearing for correctness. A missing file is
        a documented Bucket C finding, not a crash condition.
        """
        task_name = self.task_template.get_name()
        path = os.path.join(
            self.config["paths"]["data_registry"],
            "task_templates",
            f"{task_name}.yaml",
        )
        try:
            with open(path, encoding="utf-8") as f:
                raw_text = f.read()
        except FileNotFoundError:
            return {}
        dataset_name = getattr(getattr(self, "ctx", None), "dataset_name", None)
        raw_text = dataset_texts.substitute(
            f"task-template:{task_name}.yaml",
            raw_text,
            dataset_name,
        )
        return yaml.safe_load(raw_text) or {}

    @abstractmethod
    def run(self, **kwargs) -> Any:
        ...
