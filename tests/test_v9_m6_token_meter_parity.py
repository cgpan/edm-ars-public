"""Pre-M6 Token-Meter Parity & Official Pricing Verification Tests (`$0` API calls).

Verifies 100% penny-for-penny agreement between `src.cost` (`extract_usage` + `cost_usd`),
`src.research.llm_router` (`estimate_cost_usd` + `DEFAULT_PRICING`), `config.yaml`, and
`runs/v9_qmars_sonnet_haiku.yaml` against official Anthropic Claude 5.5 and DeepSeek V4 Flash pricing:
  - Claude Sonnet 5.5: $2.00/M input, $2.50/M 5m cache write, $0.10/M cache read, $10.00/M output.
  - Claude Haiku 5.5 <=100k: $0.10/M input, $0.125/M 5m cache write, $0.01/M cache read, $0.50/M output.
  - Claude Haiku 5.5 >100k:  $0.50/M input, $0.625/M 5m cache write, $0.05/M cache read, $2.50/M output.
  - DeepSeek Flash off-peak: $0.15/M cache miss, $0.003/M cache hit, $0.60/M output.
  - DeepSeek Flash peak (01:00-04:00 & 06:00-10:00 UTC Mon-Fri): 2x off-peak ($0.30 / $0.006 / $1.20).
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from qmars.kernel import UnifiedLLMRouter
from src.cost import cost_usd, extract_usage, load_pricing, root_config
from src.research.llm_router import DEFAULT_PRICING, estimate_cost_usd

REPO_ROOT = Path(__file__).resolve().parents[1]
V9_SONNET_HAIKU_PROFILE = REPO_ROOT / "runs" / "v9_qmars_sonnet_haiku.yaml"


def test_config_and_v9_profile_match_official_claude_and_deepseek_rates() -> None:
    root_rates = load_pricing(root_config())
    v9_cfg = yaml.safe_load(V9_SONNET_HAIKU_PROFILE.read_text(encoding="utf-8"))
    v9_rates = load_pricing(v9_cfg)

    for label, rates in (("config.yaml", root_rates), ("v9_qmars_sonnet_haiku.yaml", v9_rates), ("DEFAULT_PRICING", DEFAULT_PRICING)):
        sonnet = rates["claude-sonnet-5-5"]
        assert sonnet["input"] == pytest.approx(2.00), label
        assert sonnet["cache_write"] == pytest.approx(2.50), label
        assert sonnet["cached_input"] == pytest.approx(0.10), label
        assert sonnet["output"] == pytest.approx(10.00), label

        haiku = rates["claude-haiku-5-5"]
        assert haiku["input"] == pytest.approx(0.10), label
        assert haiku["cache_write"] == pytest.approx(0.125), label
        assert haiku["cached_input"] == pytest.approx(0.01), label
        assert haiku["output"] == pytest.approx(0.50), label
        assert haiku["long_context_threshold"] == 100_000, label
        assert haiku["long_context"]["input"] == pytest.approx(0.50), label
        assert haiku["long_context"]["cache_write"] == pytest.approx(0.625), label
        assert haiku["long_context"]["cached_input"] == pytest.approx(0.05), label
        assert haiku["long_context"]["output"] == pytest.approx(2.50), label

        ds = rates["deepseek-flash"]
        assert ds["input"] == pytest.approx(0.15), label
        assert ds["cached_input"] == pytest.approx(0.003), label
        assert ds["output"] == pytest.approx(0.60), label


def test_router_estimate_cost_matches_src_cost_penny_for_penny() -> None:
    pricing = load_pricing(root_config())

    # 1. Anthropic Sonnet 5.5 disjoint uncached + cache_write + cache_read
    resp_sonnet = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=8_000,
            cache_creation_input_tokens=25_000,
            cache_read_input_tokens=60_000,
            output_tokens=3_000,
        )
    )
    u_sonnet = extract_usage(resp_sonnet, "manuscript_writer", "claude-sonnet-5-5", "anthropic")
    c_v7 = cost_usd(u_sonnet, pricing)
    c_v9 = estimate_cost_usd(
        "claude-sonnet-5-5",
        u_sonnet.prompt_tokens,
        u_sonnet.completion_tokens,
        cached_tokens=u_sonnet.cached_prompt_tokens,
        cache_creation_tokens=u_sonnet.cache_creation_tokens,
    )
    # 8k*2.0 + 25k*2.5 + 60k*0.1 + 3k*10.0 = 16 + 62.5 + 6 + 30 = $0.1145
    assert c_v7 == pytest.approx(0.1145, abs=1e-12)
    assert c_v9 == pytest.approx(c_v7, abs=1e-12)

    # 2. Anthropic Haiku 5.5 <=100k vs >100k (5x long-context tier)
    resp_haiku_long = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=15_000,
            cache_creation_input_tokens=10_000,
            cache_read_input_tokens=90_000,
            output_tokens=4_000,
        )
    )
    u_hl = extract_usage(resp_haiku_long, "micro_falsifier", "claude-haiku-5-5", "anthropic")
    assert u_hl.prompt_tokens == 115_000
    c_hl_v7 = cost_usd(u_hl, pricing)
    c_hl_v9 = estimate_cost_usd(
        "claude-haiku-5-5",
        u_hl.prompt_tokens,
        u_hl.completion_tokens,
        cached_tokens=u_hl.cached_prompt_tokens,
        cache_creation_tokens=u_hl.cache_creation_tokens,
    )
    assert c_hl_v9 == pytest.approx(c_hl_v7, abs=1e-12)

    # 3. DeepSeek Flash off-peak (14:00 UTC Wed) vs peak (02:30 UTC Wed = 2x)
    offpeak_dt = datetime(2026, 12, 16, 14, 0, tzinfo=UTC)
    peak_dt = datetime(2026, 12, 16, 2, 30, tzinfo=UTC)
    c_off = estimate_cost_usd(
        "deepseek-flash",
        100_000,
        10_000,
        cached_tokens=60_000,
        timestamp_utc=offpeak_dt,
    )
    c_peak = estimate_cost_usd(
        "deepseek-flash",
        100_000,
        10_000,
        cached_tokens=60_000,
        timestamp_utc=peak_dt,
    )
    assert c_off == pytest.approx((40_000 * 0.15 + 60_000 * 0.003 + 10_000 * 0.60) / 1_000_000.0, abs=1e-12)
    assert c_peak == pytest.approx(2.0 * c_off, abs=1e-12)

    # 4. Verify v9_qmars_sonnet_haiku.yaml routes 100% of stages to Anthropic Sonnet 5.5 + Haiku 5.5
    router = UnifiedLLMRouter(profile_path=V9_SONNET_HAIKU_PROFILE, mock_caller=lambda *_: "{}")
    for st in (
        "query_planner",
        "gap_synthesizer",
        "gap_critic",
        "protocol_drafter",
        "ademp_red_teamer",
        "sim_codegen",
        "empirical_codegen",
        "display_vision_audit",
        "manuscript_writer",
        "micro_falsifier",
        "pdf_falsifier_loop",
        "methods_reviewer",
        "final_sonnet_cert",
    ):
        rt = router.resolve_route(st)
        assert rt.provider == "anthropic"
        assert rt.model in {"claude-sonnet-5-5", "claude-haiku-5-5"}
