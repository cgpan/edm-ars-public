"""Budget-aware multi-provider LLM router for the automated Phase 2 pipeline.

Routes each Phase 2 stage across ``deepseek-flash`` and ``claude-haiku-5-5``
(reserving ``claude-sonnet-5-5`` strictly for optional final certification),
enforces fail-closed USD budget caps per provider, tracks every call to a
persistent JSON ledger, and supports deterministic mock callables for 100%
offline unit testing.

Follows ``src/agents/base.py`` conventions:
- Claude 4.7+ / 5.x models omit ``temperature`` and use ``output_config={"effort": ...}``.
- DeepSeek Flash uses streaming with ``max_tokens >= 8192`` and exponential backoff.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

DEFAULT_PROFILE_PATH = (
    Path(__file__).resolve().parents[2] / "runs" / "v7_phase2_deepseek_haiku.yaml"
)
V8_DEFAULT_PROFILE_PATH = (
    Path(__file__).resolve().parents[2] / "runs" / "v8_qmars_deepseek_haiku.yaml"
)
FORBIDDEN_MODELS: frozenset[str] = frozenset({"deepseek-v4-pro"})

_CLAUDE_OMIT_TEMP_RE = re.compile(r"^claude-[a-z]+-(?:4-[789]|5)(?:$|[-.])", re.IGNORECASE)

DEFAULT_PRICING: dict[str, dict[str, Any]] = {
    "deepseek-flash": {"input": 0.15, "cached_input": 0.003, "output": 0.60},
    "deepseek-v4-flash": {"input": 0.15, "cached_input": 0.003, "output": 0.60},
    "claude-haiku-5-5": {
        "input": 0.10,
        "cached_input": 0.01,
        "cache_write": 0.125,
        "output": 0.50,
        "long_context_threshold": 100_000,
        "long_context": {
            "input": 0.50,
            "cached_input": 0.05,
            "cache_write": 0.625,
            "output": 2.50,
        },
    },
    "claude-sonnet-5-5": {"input": 2.00, "cached_input": 0.10, "cache_write": 2.50, "output": 10.00},
    "claude-sonnet-5-6": {"input": 2.00, "cached_input": 0.10, "cache_write": 2.50, "output": 10.00},
    "claude-opus-5-5": {"input": 4.00, "cached_input": 0.20, "cache_write": 5.00, "output": 20.00},
}

_DEEPSEEK_PEAK_WINDOWS_UTC: tuple[tuple[int, int], ...] = (
    (1 * 60, 4 * 60),   # 01:00-04:00 UTC Mon-Fri
    (6 * 60, 10 * 60),  # 06:00-10:00 UTC Mon-Fri
)


def _is_deepseek_peak_utc(moment: datetime | None = None) -> bool:
    at = (moment or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if at.weekday() not in (0, 1, 2, 3, 4):
        return False
    minute = at.hour * 60 + at.minute
    return any(start <= minute < end for start, end in _DEEPSEEK_PEAK_WINDOWS_UTC)


class BudgetExceededError(RuntimeError):
    """Raised before making an LLM call when a provider or total USD cap is reached."""


@dataclass(frozen=True)
class StageRoute:
    stage: str
    provider: str
    model: str
    max_tokens: int = 8192
    temperature: float | None = 0.2
    effort: str | None = None
    thinking_enabled: bool = False


@dataclass(frozen=True)
class LLMCallResult:
    stage: str
    provider: str
    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0
    cost_usd: float = 0.0
    elapsed_sec: float = 0.0
    finish_reason: str = "stop"
    cache_creation_tokens: int = 0
    backend: str | None = None
    billing_mode: str | None = None
    estimated_api_equivalent_cost_usd: float | None = None
    request_id: str | None = None
    claude_code_version: str | None = None

    def to_record(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": self.stage,
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "elapsed_sec": round(self.elapsed_sec, 2),
            "finish_reason": self.finish_reason,
        }
        if self.backend is not None:
            rec["backend"] = self.backend
        if self.billing_mode is not None:
            rec["billing_mode"] = self.billing_mode
        if self.estimated_api_equivalent_cost_usd is not None:
            rec["estimated_api_equivalent_cost_usd"] = round(
                float(self.estimated_api_equivalent_cost_usd), 6
            )
        if self.request_id is not None:
            rec["request_id"] = self.request_id
        if self.claude_code_version is not None:
            rec["claude_code_version"] = self.claude_code_version
        return rec


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    cached_tokens: int = 0,
    cache_creation_tokens: int = 0,
    pricing_table: Mapping[str, Mapping[str, Any]] | None = None,
    timestamp_utc: datetime | None = None,
    apply_deepseek_peak: bool = False,
) -> float:
    """Compute exact USD cost for one LLM call using normalized total `prompt_tokens`.

    `prompt_tokens` follows the repo-wide `src.cost` invariant across all providers:
      `uncached_input = prompt_tokens - cached_tokens - cache_creation_tokens`.
    """
    table = pricing_table or DEFAULT_PRICING
    base_rates = dict(table.get(model) or DEFAULT_PRICING.get(model) or {"input": 0.20, "output": 0.80})
    total_in = max(0, int(prompt_tokens))
    cached_in = max(0, int(cached_tokens))
    cache_write_in = max(0, int(cache_creation_tokens))
    uncached_in = max(0, total_in - cached_in - cache_write_in)
    out_tok = max(0, int(completion_tokens))

    threshold = base_rates.get("long_context_threshold")
    long_rates = base_rates.get("long_context")
    if (
        isinstance(threshold, (int, float))
        and threshold > 0
        and isinstance(long_rates, Mapping)
        and total_in > threshold
    ):
        base_rates = {**base_rates, **dict(long_rates)}

    peak_mult = 1.0
    if (
        (apply_deepseek_peak or timestamp_utc is not None)
        and model.startswith("deepseek-")
        and _is_deepseek_peak_utc(timestamp_utc)
    ):
        peak_mult = 2.0

    in_rate = float(base_rates.get("input", 0.20)) * peak_mult
    cached_rate = float(base_rates.get("cached_input", in_rate * 0.1)) * (
        peak_mult if model.startswith("deepseek-") else 1.0
    )
    cache_write_rate = float(base_rates.get("cache_write", in_rate * 1.25))
    out_rate = float(base_rates.get("output", 0.80)) * peak_mult
    return (
        uncached_in * in_rate
        + cache_write_in * cache_write_rate
        + cached_in * cached_rate
        + out_tok * out_rate
    ) / 1_000_000.0


def parse_json_payload(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from an LLM response (handling fences and minor escapes)."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty LLM response where JSON was expected.")
    candidates: list[str] = []
    if "```" in raw:
        for block in raw.split("```"):
            b = block.strip()
            if b.lower().startswith("json"):
                b = b[4:].strip()
            if b.startswith("{") and b.endswith("}"):
                candidates.append(b)
    s0, e0 = raw.find("{"), raw.rfind("}")
    if s0 >= 0 and e0 > s0:
        candidates.append(raw[s0 : e0 + 1])

    last_err: Exception | None = None
    for cand in candidates:
        for variant in (
            cand,
            re.sub(r",(\s*[}\]])", r"\1", cand),
            re.sub(r"[\x00-\x1f]+", " ", re.sub(r",(\s*[}\]])", r"\1", cand)),
        ):
            try:
                obj = json.loads(variant)
                if isinstance(obj, dict):
                    return obj
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        # Try escaping stray LaTeX backslashes not forming valid JSON escapes
        try:
            fixed_bs = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", cand)
            fixed_bs = re.sub(r"[\x00-\x1f]+", " ", re.sub(r",(\s*[}\]])", r"\1", fixed_bs))
            obj = json.loads(fixed_bs)
            if isinstance(obj, dict):
                return obj
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise ValueError(f"Could not extract valid JSON object ({last_err}): {raw[:240]!r}")


@dataclass
class Phase2BudgetTracker:
    """Thread-safe per-provider USD budget guard and ledger."""

    total_cap_usd: float = 5.00
    anthropic_cap_usd: float = 2.50
    deepseek_cap_usd: float = 2.50
    records: list[dict[str, Any]] = field(default_factory=list)
    auto_save_path: Path | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def total_spend_usd(self) -> float:
        return sum(float(r.get("cost_usd", 0.0)) for r in self.records)

    def provider_spend_usd(self, provider: str) -> float:
        p = provider.lower()
        return sum(
            float(r.get("cost_usd", 0.0))
            for r in self.records
            if str(r.get("provider", "")).lower() == p
        )

    def check_before_call(self, provider: str, stage: str) -> None:
        with self._lock:
            tot = self.total_spend_usd
            if tot >= self.total_cap_usd:
                raise BudgetExceededError(
                    f"Phase 2 total budget cap (${self.total_cap_usd:.2f}) reached "
                    f"(spent ${tot:.4f}) before stage '{stage}'."
                )
            p = provider.lower()
            if p == "anthropic" and self.provider_spend_usd("anthropic") >= self.anthropic_cap_usd:
                raise BudgetExceededError(
                    f"Anthropic budget cap (${self.anthropic_cap_usd:.2f}) reached "
                    f"(spent ${self.provider_spend_usd('anthropic'):.4f}) before stage '{stage}'."
                )
            if p == "deepseek" and self.provider_spend_usd("deepseek") >= self.deepseek_cap_usd:
                raise BudgetExceededError(
                    f"DeepSeek budget cap (${self.deepseek_cap_usd:.2f}) reached "
                    f"(spent ${self.provider_spend_usd('deepseek'):.4f}) before stage '{stage}'."
                )

    def record(self, result: LLMCallResult) -> None:
        with self._lock:
            self.records.append(result.to_record())
            if self.auto_save_path is not None:
                self._write_locked(self.auto_save_path)

    def _summary_locked(self) -> dict[str, Any]:
        by_prov: dict[str, float] = {}
        by_stage: dict[str, float] = {}
        for r in self.records:
            p = str(r.get("provider", "unknown"))
            s = str(r.get("stage", "unknown"))
            c = float(r.get("cost_usd", 0.0))
            by_prov[p] = round(by_prov.get(p, 0.0) + c, 6)
            by_stage[s] = round(by_stage.get(s, 0.0) + c, 6)
        return {
            "n_calls": len(self.records),
            "total_spend_usd": round(self.total_spend_usd, 6),
            "by_provider_usd": by_prov,
            "by_stage_usd": by_stage,
            "caps_usd": {
                "total": self.total_cap_usd,
                "anthropic": self.anthropic_cap_usd,
                "deepseek": self.deepseek_cap_usd,
            },
            "calls": list(self.records),
        }

    def _write_locked(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._summary_locked(), indent=2) + "\n", encoding="utf-8")

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return self._summary_locked()

    def save(self, path: str | Path) -> None:
        p = Path(path)
        with self._lock:
            self._write_locked(p)

    @classmethod
    def load_or_create(
        cls,
        path: str | Path,
        *,
        total_cap_usd: float = 5.00,
        anthropic_cap_usd: float = 2.50,
        deepseek_cap_usd: float = 2.50,
    ) -> "Phase2BudgetTracker":
        p = Path(path)
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                calls = [c for c in (data.get("calls") or []) if isinstance(c, dict)]
                return cls(
                    total_cap_usd=total_cap_usd,
                    anthropic_cap_usd=anthropic_cap_usd,
                    deepseek_cap_usd=deepseek_cap_usd,
                    records=calls,
                    auto_save_path=p,
                )
            except (ValueError, OSError):
                pass
        return cls(
            total_cap_usd=total_cap_usd,
            anthropic_cap_usd=anthropic_cap_usd,
            deepseek_cap_usd=deepseek_cap_usd,
            auto_save_path=p,
        )


MockCaller = Callable[[str, str, str, StageRoute], str]


class Phase2LLMRouter:
    """Routes Phase 2 LLM stages across DeepSeek Flash & Claude Haiku/Sonnet with fallback."""

    def __init__(
        self,
        *,
        profile_path: str | Path | None = None,
        config: Mapping[str, Any] | None = None,
        budget: Phase2BudgetTracker | None = None,
        fallback_to_deepseek_on_anthropic_cap: bool = True,
        mock_caller: MockCaller | None = None,
        deepseek_only: bool = False,
    ) -> None:
        if config is not None:
            self.config = dict(config)
        else:
            p = Path(profile_path) if profile_path else DEFAULT_PROFILE_PATH
            self.config = yaml.safe_load(p.read_text(encoding="utf-8")) if p.is_file() else {}
        p2_cfg = self.config.get("qmars") or self.config.get("phase2") or {}
        caps = p2_cfg.get("budget_caps_usd") or {}
        self.budget = budget or Phase2BudgetTracker(
            total_cap_usd=float(caps.get("total_run_cap", 5.00)),
            anthropic_cap_usd=float(caps.get("anthropic_run_cap", 2.50)),
            deepseek_cap_usd=float(caps.get("deepseek_run_cap", 2.50)),
        )
        self.pricing = (self.config.get("pricing") or {}).get("per_million_tokens") or DEFAULT_PRICING
        self.fallback_to_deepseek = fallback_to_deepseek_on_anthropic_cap
        self.mock_caller = mock_caller
        self.deepseek_only = deepseek_only
        self._stages_cfg: dict[str, Any] = dict(p2_cfg.get("stages") or {})
        for st_name, st_cfg in self._stages_cfg.items():
            if isinstance(st_cfg, Mapping):
                mdl = str(st_cfg.get("model") or "").strip().lower()
                if mdl in FORBIDDEN_MODELS:
                    raise ValueError(
                        f"Stage {st_name!r} specifies forbidden model {mdl!r}; "
                        "QMARS V8 policy strictly prohibits deepseek-v4-pro."
                    )

    def resolve_route(self, stage: str) -> StageRoute:
        sc = self._stages_cfg.get(stage) or {}
        if not sc and not self.deepseek_only and self._claude_backend() == "cli":
            haiku_stages = {
                "query_planner",
                "gap_critic",
                "ademp_red_teamer",
                "protocol_red_team",
                "display_vision_audit",
                "micro_falsifier",
                "methods_reviewer_dev",
                "rr_referee_3",
            }
            provider = "anthropic"
            model = "claude-haiku-5-5" if stage in haiku_stages else "claude-sonnet-5-5"
        else:
            provider = str(sc.get("provider") or "deepseek").lower()
            model = str(sc.get("model") or "deepseek-flash")
        if model.strip().lower() in FORBIDDEN_MODELS:
            raise ValueError(
                f"Stage {stage!r} resolved to forbidden model {model!r}; "
                "QMARS V8 policy strictly prohibits deepseek-v4-pro."
            )
        max_tokens = int(sc.get("max_tokens") or 8192)
        temp = sc.get("temperature", 0.2)
        effort = sc.get("effort")
        thinking_enabled = bool(sc.get("thinking", False))
        if self.deepseek_only and provider == "anthropic":
            provider = "deepseek"
            model = "deepseek-flash"
            effort = None
            temp = 0.2
            max_tokens = max(max_tokens, 8192)
        return StageRoute(
            stage=stage,
            provider=provider,
            model=model,
            max_tokens=max_tokens,
            temperature=float(temp) if temp is not None else None,
            effort=str(effort) if effort else None,
            thinking_enabled=thinking_enabled,
        )

    def _claude_backend(self) -> str:
        from src.claude_cli_backend import resolve_claude_backend

        return resolve_claude_backend(self.config)

    def _can_use_anthropic(self) -> bool:
        if self._claude_backend() == "cli":
            return True
        return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())

    def _call_deepseek(
        self, route: StageRoute, system_prompt: str, user_prompt: str, max_retries: int = 3
    ) -> LLMCallResult:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set.")
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        last_err: Exception | None = None
        cur_max_tokens = max(route.max_tokens, 1024)
        for attempt in range(1, max_retries + 1):
            t0 = time.time()
            try:
                chunks: list[str] = []
                p_tok, c_tok, cached_tok = 0, 0, 0
                finish_reason = "stop"
                ds_kwargs: dict[str, Any] = {
                    "model": route.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": cur_max_tokens,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "timeout": 300.0,
                }
                if route.thinking_enabled:
                    ds_kwargs["max_tokens"] = max(cur_max_tokens, 32768)
                else:
                    ds_kwargs["temperature"] = route.temperature if route.temperature is not None else 0.2
                    ds_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                stream = client.chat.completions.create(**ds_kwargs)
                for ev in stream:
                    u = getattr(ev, "usage", None)
                    if u is not None:
                        p_tok = int(getattr(u, "prompt_tokens", 0) or 0)
                        c_tok = int(getattr(u, "completion_tokens", 0) or 0)
                        hit_top = int(getattr(u, "prompt_cache_hit_tokens", 0) or 0)
                        details = getattr(u, "prompt_tokens_details", None)
                        hit_det = int(getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
                        cached_tok = hit_top or hit_det
                    for ch in getattr(ev, "choices", None) or ():
                        delta = getattr(ch, "delta", None)
                        piece = getattr(delta, "content", None) if delta is not None else None
                        if piece:
                            chunks.append(piece)
                        fr = getattr(ch, "finish_reason", None)
                        if fr:
                            finish_reason = str(fr)
                text = "".join(chunks).strip()
                if text and finish_reason != "length":
                    cost = estimate_cost_usd(
                        route.model,
                        p_tok,
                        c_tok,
                        cached_tokens=cached_tok,
                        pricing_table=self.pricing,
                        apply_deepseek_peak=True,
                    )
                    return LLMCallResult(
                        stage=route.stage,
                        provider="deepseek",
                        model=route.model,
                        text=text,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        cached_tokens=cached_tok,
                        cost_usd=cost,
                        elapsed_sec=time.time() - t0,
                        finish_reason=finish_reason,
                    )
                last_err = RuntimeError(
                    f"DeepSeek empty/truncated response (finish_reason={finish_reason}, "
                    f"max_tokens={cur_max_tokens}) attempt {attempt}"
                )
                print(
                    f"[llm_router] {route.stage}: {last_err} (len={len(text)}, c_tok={c_tok})",
                    file=sys.stderr,
                    flush=True,
                )
                if finish_reason == "length":
                    cur_max_tokens = min(65536, cur_max_tokens * 2)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(
                    f"[llm_router] {route.stage}: attempt {attempt} error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if "402" in str(exc) or "Insufficient Balance" in str(exc):
                    break
                time.sleep(min(4.0 * attempt, 20.0))
        raise RuntimeError(f"DeepSeek stage '{route.stage}' failed after {max_retries} attempts: {last_err}")

    def _call_anthropic(
        self, route: StageRoute, system_prompt: str, user_prompt: str, max_retries: int = 4
    ) -> LLMCallResult:
        if self._claude_backend() == "cli":
            from src.claude_cli_backend import call_claude_detailed

            cli_res = call_claude_detailed(
                prompt=user_prompt,
                model=route.model,
                system_prompt=system_prompt,
                backend="cli",
                config=self.config,
                effort=route.effort,
                temperature=route.temperature,
                max_tokens=route.max_tokens,
                unsupported_param_policy="warn",
            )
            meta = cli_res.metadata
            est_cost = estimate_cost_usd(
                meta.actual_model or route.model,
                meta.total_prompt_tokens,
                meta.output_tokens,
                cached_tokens=meta.cache_read_input_tokens,
                cache_creation_tokens=meta.cache_creation_input_tokens,
                pricing_table=self.pricing,
            )
            return LLMCallResult(
                stage=route.stage,
                provider="anthropic",
                model=meta.actual_model or route.model,
                text=cli_res.text,
                prompt_tokens=meta.total_prompt_tokens,
                completion_tokens=meta.output_tokens,
                cached_tokens=meta.cache_read_input_tokens,
                cache_creation_tokens=meta.cache_creation_input_tokens,
                cost_usd=0.0,
                elapsed_sec=meta.duration_sec,
                finish_reason=meta.stop_reason or "end_turn",
                backend="cli",
                billing_mode="subscription_included",
                estimated_api_equivalent_cost_usd=est_cost,
                request_id=meta.request_id,
                claude_code_version=meta.claude_code_version,
            )

        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        import anthropic

        client = anthropic.Anthropic(api_key=api_key, timeout=300.0)
        last_err: Exception | None = None
        cur_max_tok = int(route.max_tokens)
        for attempt in range(1, max_retries + 1):
            t0 = time.time()
            try:
                use_ephemeral_cache = bool(
                    ((self.config.get("anthropic") or {}).get("prompt_caching", True))
                    and system_prompt
                    and len(system_prompt) >= 2048
                )
                sys_payload: Any = (
                    [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
                    if use_ephemeral_cache
                    else system_prompt
                )
                kwargs: dict[str, Any] = {
                    "model": route.model,
                    "max_tokens": cur_max_tok,
                    "system": sys_payload,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
                if _CLAUDE_OMIT_TEMP_RE.match(route.model):
                    if "haiku" in route.model.lower() and not route.thinking_enabled:
                        kwargs["thinking"] = {"type": "disabled"}
                        kwargs["max_tokens"] = min(cur_max_tok, 16384)
                    elif route.effort:
                        kwargs["output_config"] = {"effort": route.effort}
                elif route.temperature is not None:
                    kwargs["temperature"] = route.temperature

                with client.messages.stream(**kwargs) as stream:
                    resp = stream.get_final_message()
                parts = [
                    getattr(blk, "text", "")
                    for blk in (getattr(resp, "content", None) or ())
                    if getattr(blk, "type", "") == "text"
                ]
                text = "\n".join(p for p in parts if p).strip()
                usage = getattr(resp, "usage", None)
                uncached_in = int(getattr(usage, "input_tokens", 0) or 0)
                c_tok = int(getattr(usage, "output_tokens", 0) or 0)
                cached_tok = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
                cache_create_tok = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
                total_p_tok = uncached_in + cached_tok + cache_create_tok
                fr = str(getattr(resp, "stop_reason", "end_turn") or "end_turn")
                if text and fr != "max_tokens":
                    cost = estimate_cost_usd(
                        route.model,
                        total_p_tok,
                        c_tok,
                        cached_tokens=cached_tok,
                        cache_creation_tokens=cache_create_tok,
                        pricing_table=self.pricing,
                    )
                    return LLMCallResult(
                        stage=route.stage,
                        provider="anthropic",
                        model=route.model,
                        text=text,
                        prompt_tokens=total_p_tok,
                        completion_tokens=c_tok,
                        cached_tokens=cached_tok,
                        cache_creation_tokens=cache_create_tok,
                        cost_usd=cost,
                        elapsed_sec=time.time() - t0,
                        finish_reason=fr,
                    )
                if fr == "max_tokens":
                    cur_max_tok = min(64000, max(cur_max_tok * 2, 32768))
                last_err = RuntimeError(f"Anthropic empty/truncated response (stop_reason={fr}, len={len(text)})")
                print(f"[llm_router] {route.stage}: {last_err}", file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"[llm_router] {route.stage}: Anthropic attempt {attempt} error: {exc}", file=sys.stderr, flush=True)
                time.sleep(min(4.0 * attempt, 20.0))
        raise RuntimeError(f"Anthropic stage '{route.stage}' failed after {max_retries} attempts: {last_err}")

    def call(
        self,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        *,
        route_override: StageRoute | None = None,
    ) -> LLMCallResult:
        route = route_override or self.resolve_route(stage)
        if route.model.strip().lower() in FORBIDDEN_MODELS:
            raise ValueError(
                f"Stage {stage!r} attempted to invoke forbidden model {route.model!r}; "
                "QMARS V8 policy strictly prohibits deepseek-v4-pro."
            )

        # Auto-fallback from Anthropic to DeepSeek Flash if ANTHROPIC_API_KEY missing or Anthropic cap reached
        if route.provider == "anthropic" and self.mock_caller is None:
            anth_cap_hit = (
                self.budget.provider_spend_usd("anthropic") >= self.budget.anthropic_cap_usd
            )
            if (not self._can_use_anthropic() or anth_cap_hit) and self.fallback_to_deepseek:
                route = StageRoute(
                    stage=route.stage,
                    provider="deepseek",
                    model="deepseek-flash",
                    max_tokens=max(route.max_tokens, 8192),
                    temperature=0.2,
                )

        self.budget.check_before_call(route.provider, stage)

        if self.mock_caller is not None:
            t0 = time.time()
            text = self.mock_caller(stage, system_prompt, user_prompt, route)
            p_tok = max(1, (len(system_prompt) + len(user_prompt)) // 4)
            c_tok = max(1, len(text) // 4)
            est_cost = estimate_cost_usd(route.model, p_tok, c_tok, pricing_table=self.pricing)
            is_sub_cli = route.provider == "anthropic" and self._claude_backend() == "cli"
            res = LLMCallResult(
                stage=stage,
                provider=route.provider,
                model=route.model,
                text=text,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=0.0 if is_sub_cli else est_cost,
                elapsed_sec=time.time() - t0,
                backend="cli" if is_sub_cli else None,
                billing_mode="subscription_included" if is_sub_cli else None,
                estimated_api_equivalent_cost_usd=est_cost if is_sub_cli else None,
            )
            self.budget.record(res)
            return res

        if route.provider == "anthropic":
            try:
                res = self._call_anthropic(route, system_prompt, user_prompt)
            except Exception as exc:
                from src.claude_cli_backend import ClaudeBackendError

                # Never fall back to paid providers on subscription CLI safeguard errors
                if isinstance(exc, ClaudeBackendError) or self._claude_backend() == "cli":
                    raise
                if not self.fallback_to_deepseek:
                    raise
                is_codegen = stage in {"sim_codegen", "empirical_codegen"}
                fb_route = StageRoute(
                    stage=route.stage,
                    provider="deepseek",
                    model="deepseek-flash",
                    max_tokens=48000 if is_codegen else max(route.max_tokens, 8192),
                    temperature=0.2,
                    thinking_enabled=is_codegen,
                )
                self.budget.check_before_call("deepseek", stage)
                res = self._call_deepseek(fb_route, system_prompt, user_prompt)
        elif route.provider == "deepseek":
            sonnet_fb_stages = {
                "gap_synthesizer",
                "protocol_drafter",
                "sim_codegen",
                "empirical_codegen",
                "manuscript_writer",
                "pdf_falsifier_loop",
            }
            fb_model = "claude-sonnet-5-5" if route.stage in sonnet_fb_stages else "claude-haiku-5-5"
            fb_rt = StageRoute(
                stage=route.stage,
                provider="anthropic",
                model=fb_model,
                max_tokens=min(max(route.max_tokens, 8192), 24576),
                temperature=0.2 if fb_model == "claude-haiku-5-5" else None,
                effort="low" if fb_model == "claude-sonnet-5-5" else None,
                thinking_enabled=False,
            )
            if getattr(self, "_deepseek_exhausted", False) and os.environ.get("ANTHROPIC_API_KEY"):
                self.budget.check_before_call("anthropic", stage)
                res = self._call_anthropic(fb_rt, system_prompt, user_prompt)
            else:
                try:
                    res = self._call_deepseek(route, system_prompt, user_prompt)
                except Exception as exc:
                    if not os.environ.get("ANTHROPIC_API_KEY"):
                        raise
                    if "402" in str(exc) or "Insufficient Balance" in str(exc):
                        self._deepseek_exhausted = True
                    self.budget.check_before_call("anthropic", stage)
                    res = self._call_anthropic(fb_rt, system_prompt, user_prompt)
        else:
            raise ValueError(f"Unsupported Phase 2 provider: {route.provider!r}")

        self.budget.record(res)
        return res

    def call_json(
        self,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        *,
        route_override: StageRoute | None = None,
        max_parse_retries: int = 2,
    ) -> tuple[dict[str, Any], LLMCallResult]:
        """Call an LLM stage and parse strict JSON, retrying once with repair prompt if malformed."""
        last_err: Exception | None = None
        prompt = user_prompt
        for attempt in range(1, max_parse_retries + 1):
            res = self.call(stage, system_prompt, prompt, route_override=route_override)
            try:
                return parse_json_payload(res.text), res
            except ValueError as exc:
                last_err = exc
                prompt = (
                    f"{user_prompt}\n\n"
                    f"IMPORTANT: Your previous response was not valid JSON ({exc}). "
                    "Return ONLY a single compact, strictly valid RFC-8259 JSON object. "
                    "Avoid unescaped double quotes and LaTeX backslashes inside string values."
                )
        raise ValueError(f"Stage '{stage}' failed JSON parsing after {max_parse_retries} attempts: {last_err}")
