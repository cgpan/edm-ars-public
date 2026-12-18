"""Unified Multi-Provider LLM Router (`qmars/kernel/llm.py`) bridging Methodological & Empirical tracks.

Combines `Phase2LLMRouter` (budget caps, HTTP 402 failover, mock injection) with empirical
`src/agents/provider_resolver.py` stage fallback, `src/cost.py` UTC peak/off-peak pricing,
and standardized `token_usage.jsonl` emission.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.agents.provider_resolver import (
    resolve_max_tokens_for_stage,
    resolve_provider_for_stage,
)
from src.cost import TokenUsage, cost_usd, load_pricing
from src.research.llm_router import (
    FORBIDDEN_MODELS,
    LLMCallResult,
    MockCaller,
    Phase2BudgetTracker,
    Phase2LLMRouter,
    StageRoute,
)


class UnifiedLLMRouter(Phase2LLMRouter):
    """Drop-in superset of `Phase2LLMRouter` resolving both methodology & empirical stages."""

    def __init__(
        self,
        *,
        profile_path: str | Path | None = None,
        config: Mapping[str, Any] | None = None,
        budget: Phase2BudgetTracker | None = None,
        fallback_to_deepseek_on_anthropic_cap: bool = True,
        mock_caller: MockCaller | None = None,
        deepseek_only: bool = False,
        token_usage_jsonl_path: str | Path | None = None,
    ) -> None:
        super().__init__(
            profile_path=profile_path,
            config=config,
            budget=budget,
            fallback_to_deepseek_on_anthropic_cap=fallback_to_deepseek_on_anthropic_cap,
            mock_caller=mock_caller,
            deepseek_only=deepseek_only,
        )
        self.token_usage_jsonl_path = Path(token_usage_jsonl_path) if token_usage_jsonl_path else None
        self._v7_pricing = load_pricing(self.config) if self.config else {}

    def resolve_route(self, stage: str) -> StageRoute:
        if stage in self._stages_cfg:
            return super().resolve_route(stage)
        # Fallback to empirical V7 stage routing (`per_stage_providers`, `models`, `<provider>.models`)
        if self.config and any(
            k in self.config for k in ("per_stage_providers", "models", "llm_provider", "v7")
        ):
            cfg_dict = dict(self.config)
            # Also accept `v7.routing.<stage>` shorthand if present
            v7_routing = ((cfg_dict.get("v7") or {}).get("routing") or {}) if isinstance(cfg_dict.get("v7"), Mapping) else {}
            if stage in v7_routing and "per_stage_providers" not in cfg_dict:
                cfg_dict["per_stage_providers"] = dict(v7_routing)
            spec = resolve_provider_for_stage(stage, cfg_dict)
            prov = spec.name
            mdl = spec.model
            if not mdl and prov == "anthropic":
                mdl = ((cfg_dict.get("anthropic") or {}).get("models") or {}).get(stage, "")
            if mdl:
                if mdl.strip().lower() in FORBIDDEN_MODELS:
                    raise ValueError(
                        f"Stage {stage!r} resolved to forbidden model {mdl!r}; "
                        "QMARS policy strictly prohibits deepseek-v4-pro."
                    )
                if self.deepseek_only and prov == "anthropic":
                    prov = "deepseek"
                    mdl = "deepseek-flash"
                max_tok = resolve_max_tokens_for_stage(stage, cfg_dict, fallback=8192)
                if isinstance(v7_routing.get(stage), Mapping) and v7_routing[stage].get("max_tokens"):
                    max_tok = int(v7_routing[stage]["max_tokens"])
                return StageRoute(
                    stage=stage,
                    provider=prov,
                    model=mdl,
                    max_tokens=max_tok,
                    temperature=None if spec.omit_temperature else 0.2,
                    effort=spec.effort,
                    thinking_enabled=(spec.thinking in ("adaptive", "enabled", "between_tools")),
                )
        return super().resolve_route(stage)

    def _append_unified_token_usage(self, res: LLMCallResult) -> None:
        if self.token_usage_jsonl_path is None:
            return
        usage = TokenUsage(
            agent=res.stage,
            model=res.model,
            provider=res.provider,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cached_prompt_tokens=res.cached_tokens,
            cache_creation_tokens=res.cache_creation_tokens,
            backend=res.backend,
            billing_mode=res.billing_mode,
            estimated_api_equivalent_cost_usd=res.estimated_api_equivalent_cost_usd,
            request_id=res.request_id,
            claude_code_version=res.claude_code_version,
        )
        utc_cost = cost_usd(usage, self._v7_pricing) if self._v7_pricing else None
        eff_cost = round(float(utc_cost if utc_cost is not None else res.cost_usd), 6)
        rec = res.to_record()
        rec["agent"] = res.stage
        rec["cached_prompt_tokens"] = res.cached_tokens
        rec["cache_creation_tokens"] = res.cache_creation_tokens
        rec["total_tokens"] = res.prompt_tokens + res.completion_tokens
        rec["cost_usd"] = eff_cost
        self.token_usage_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.token_usage_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def call(
        self,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        *,
        route_override: StageRoute | None = None,
    ) -> LLMCallResult:
        res = super().call(stage, system_prompt, user_prompt, route_override=route_override)
        self._append_unified_token_usage(res)
        return res
