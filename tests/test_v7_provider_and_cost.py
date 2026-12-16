"""V7 M1.1 offline tests: Claude 5.5 compatibility, Anthropic prompt caching,
Anthropic vision encoding, HTTP 529 retry, Gemini provider, V7 sub-role
resolution, Anthropic cache-write/exclusive cost metering, V7 config profiles,
style_pass frontier skip, and consistency_review V7 gating.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from src.agents.base import (
    BaseAgent,
    _anthropic_image_part,
    should_omit_temperature,
)
from src.agents.provider_resolver import (
    ProviderConfig,
    ProviderConfigError,
    resolve_max_tokens_for_stage,
    resolve_provider_for_stage,
)
from src.cost import (
    TokenUsage,
    cost_usd,
    extract_usage,
    load_pricing,
    load_usage_from_checkpoint,
    summarize,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _DummyAgent(BaseAgent):
    def run(self, **kwargs):
        return ""


def _stub_ctx(tmp_path: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        dataset_name="hsls09_public",
        task_type="prediction",
        output_dir=str(tmp_path) if tmp_path is not None else "",
        revision_cycle=0,
        current_state="WRITING",
        log=[],
        errors=[],
        truncation_records=[],
    )


def _anthropic_stream_mock(text: str = "ok", *, input_tokens: int = 100, cache_read: int = 0, cache_write: int = 0, output_tokens: int = 20) -> MagicMock:
    text_block = SimpleNamespace(type="text", text=text)
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
    )
    final_msg = SimpleNamespace(
        content=[text_block],
        usage=usage,
        stop_reason="end_turn",
    )
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.__exit__.return_value = False
    stream.get_final_message.return_value = final_msg
    return stream


def _make_agent(
    monkeypatch: pytest.MonkeyPatch,
    config: dict,
    *,
    agent_name: str = "writer_prose",
    tmp_path: Path | None = None,
) -> _DummyAgent:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test")
    cfg = {
        "paths": {"agent_prompts": str(REPO_ROOT / "agent_prompts")},
        **config,
    }
    agent = _DummyAgent(
        _stub_ctx(tmp_path),
        agent_name,
        cfg,
        executor=MagicMock(),
    )
    agent.system_prompt = "System instructions for test."
    agent.skills = None
    return agent


# ---------------------------------------------------------------------------
# 1. Provider resolver: Gemini + V7 sub-roles + effort + omit_temperature
# ---------------------------------------------------------------------------


class TestProviderResolverV7:
    def test_gemini_is_known_provider(self) -> None:
        cfg = {
            "per_stage_providers": {
                "micro_falsifier": {"provider": "gemini", "model": "gemini-2.5-pro"}
            }
        }
        resolved = resolve_provider_for_stage("micro_falsifier", cfg)
        assert resolved == ProviderConfig(name="gemini", model="gemini-2.5-pro")

    def test_gemini_legacy_schema_resolves(self) -> None:
        cfg = {
            "llm_provider": "gemini",
            "gemini": {
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                "models": {"verifier": "gemini-2.5-pro"},
            },
        }
        resolved = resolve_provider_for_stage("micro_falsifier", cfg)
        assert resolved.name == "gemini"
        assert resolved.model == "gemini-2.5-pro"
        assert resolved.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"

    @pytest.mark.parametrize(
        "subrole,parent",
        [
            ("writer_technical", "writer"),
            ("writer_prose", "writer"),
            ("micro_falsifier", "verifier"),
            ("red_teamer", "problem_formulator"),
            ("critic_methodologist", "critic"),
            ("critic_substantive", "critic"),
            ("investigator", "analyst"),
            ("display_vision", "verifier"),
        ],
    )
    def test_subrole_falls_back_to_parent_stage(self, subrole: str, parent: str) -> None:
        cfg = {
            "per_stage_providers": {
                parent: {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "medium"}
            },
            "per_stage_max_tokens": {parent: 14000},
        }
        resolved = resolve_provider_for_stage(subrole, cfg)
        assert resolved.name == "anthropic"
        assert resolved.model == "claude-sonnet-5-5"
        assert resolved.effort == "medium"
        assert resolve_max_tokens_for_stage(subrole, cfg) == 14000

    def test_explicit_subrole_overrides_parent(self) -> None:
        cfg = {
            "per_stage_providers": {
                "writer": {"provider": "anthropic", "model": "claude-haiku-5-5", "effort": "low"},
                "writer_prose": {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "high"},
            }
        }
        assert resolve_provider_for_stage("writer_technical", cfg).model == "claude-haiku-5-5"
        prose = resolve_provider_for_stage("writer_prose", cfg)
        assert prose.model == "claude-sonnet-5-5"
        assert prose.effort == "high"

    def test_invalid_effort_raises(self) -> None:
        cfg = {
            "per_stage_providers": {
                "writer_prose": {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "turbo"}
            }
        }
        with pytest.raises(ProviderConfigError, match="effort"):
            resolve_provider_for_stage("writer_prose", cfg)

    def test_omit_temperature_flag_propagates_and_validates(self) -> None:
        cfg = {
            "per_stage_providers": {
                "writer": {
                    "provider": "anthropic",
                    "model": "claude-sonnet-4-6",
                    "omit_temperature": True,
                }
            }
        }
        assert resolve_provider_for_stage("writer", cfg).omit_temperature is True

        bad = {
            "per_stage_providers": {
                "writer": {
                    "provider": "anthropic",
                    "model": "claude-sonnet-4-6",
                    "omit_temperature": "yes",
                }
            }
        }
        with pytest.raises(ProviderConfigError, match="omit_temperature"):
            resolve_provider_for_stage("writer", bad)


# ---------------------------------------------------------------------------
# 2. BaseAgent: Claude 5.5 temperature omission, effort, prompt caching, vision, 529, Gemini
# ---------------------------------------------------------------------------


class TestBaseAgentClaude55AndGemini:
    def test_should_omit_temperature_detection(self) -> None:
        assert should_omit_temperature("claude-sonnet-5-5", provider="anthropic") is True
        assert should_omit_temperature("claude-haiku-5-5", provider="anthropic") is True
        assert should_omit_temperature("claude-opus-5-5", provider="anthropic") is True
        assert should_omit_temperature("claude-opus-4-7", provider="anthropic") is True
        assert should_omit_temperature("claude-sonnet-4-6", provider="anthropic") is False
        assert should_omit_temperature("claude-sonnet-5-5", provider="anthropic", omit_temperature=False) is False
        assert should_omit_temperature("claude-sonnet-4-6", provider="anthropic", omit_temperature=True) is True
        assert should_omit_temperature("MiniMax-M2.7", provider="minimax") is False

    def test_claude_55_omits_temperature_and_passes_effort_and_cache_control(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cfg = {
            "per_stage_providers": {
                "writer_prose": {
                    "provider": "anthropic",
                    "model": "claude-sonnet-5-5",
                    "effort": "medium",
                }
            }
        }
        agent = _make_agent(monkeypatch, cfg, agent_name="writer_prose", tmp_path=tmp_path)
        agent.client = MagicMock()
        agent.client.messages.stream.return_value = _anthropic_stream_mock(
            "draft section", input_tokens=500, cache_write=4000, cache_read=12000, output_tokens=300
        )

        out = agent.call_llm(
            "Write Discussion section.",
            max_tokens=4000,
            cache_prefix="RUN CONSTANT BASE CONTEXT",
        )
        assert out == "draft section"

        kwargs = agent.client.messages.stream.call_args.kwargs
        assert "temperature" not in kwargs
        assert kwargs["output_config"] == {"effort": "medium"}
        assert kwargs["system"] == [
            {
                "type": "text",
                "text": "System instructions for test.",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        assert kwargs["messages"] == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "RUN CONSTANT BASE CONTEXT",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "Write Discussion section."},
                ],
            }
        ]
        # Verify metering normalized prompt_tokens = uncached + cache_write + cache_read
        # and persisted cache_creation_tokens and provider cleanly.
        jsonl = (tmp_path / "token_usage.jsonl").read_text(encoding="utf-8").strip().splitlines()
        row = json.loads(jsonl[0])
        assert row["provider"] == "anthropic"
        assert row["prompt_tokens"] == 16500  # 500 uncached + 4000 cache_write + 12000 cache_read
        assert row["cache_creation_tokens"] == 4000
        assert row["cached_prompt_tokens"] == 12000
        assert row["completion_tokens"] == 300

    def test_claude_46_retains_temperature_and_respects_caching_disable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = {
            "anthropic": {"prompt_caching": False},
            "per_stage_providers": {
                "writer": {"provider": "anthropic", "model": "claude-sonnet-4-6"}
            },
        }
        agent = _make_agent(monkeypatch, cfg, agent_name="writer")
        agent.client = MagicMock()
        agent.client.messages.stream.return_value = _anthropic_stream_mock("legacy ok")

        agent.call_llm("dynamic", cache_prefix="prefix")
        kwargs = agent.client.messages.stream.call_args.kwargs
        assert "temperature" in kwargs
        assert kwargs["system"] == "System instructions for test."
        assert kwargs["messages"][0]["content"] == "prefix\n\ndynamic"

    def test_anthropic_vision_encodes_base64_image_block(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        img = tmp_path / "fig1.png"
        img.write_bytes(png_bytes)

        part = _anthropic_image_part(str(img))
        assert part == {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": base64.b64encode(png_bytes).decode("ascii"),
            },
        }

        cfg = {
            "per_stage_providers": {
                "display_vision": {"provider": "anthropic", "model": "claude-haiku-5-5"}
            }
        }
        agent = _make_agent(monkeypatch, cfg, agent_name="display_vision")
        agent.client = MagicMock()
        agent.client.messages.stream.return_value = _anthropic_stream_mock('{"mismatch": false}')

        agent.call_llm("Inspect figure.", image_paths=[str(img)])
        content = agent.client.messages.stream.call_args.kwargs["messages"][0]["content"]
        assert isinstance(content, list)
        assert content[0] == {"type": "text", "text": "Inspect figure."}
        assert content[1]["type"] == "image"
        assert content[1]["source"]["media_type"] == "image/png"
        assert content[1]["source"]["data"] == base64.b64encode(png_bytes).decode("ascii")

    def test_anthropic_retries_on_http_529_overloaded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = {
            "per_stage_providers": {
                "writer_prose": {"provider": "anthropic", "model": "claude-sonnet-5-5"}
            }
        }
        agent = _make_agent(monkeypatch, cfg, agent_name="writer_prose")
        agent.client = MagicMock()

        class FakeOverloadedError(Exception):
            status_code = 529

        agent.client.messages.stream.side_effect = [
            FakeOverloadedError("overloaded_error"),
            _anthropic_stream_mock("recovered after 529"),
        ]
        sleeps: list[int] = []
        monkeypatch.setattr("src.agents.base.time.sleep", lambda s: sleeps.append(s))

        result = agent.call_llm("hello")
        assert result == "recovered after 529"
        assert sleeps == [15]
        assert any("Overloaded (529)" in entry.get("message", "") for entry in agent.ctx.log)

    def test_gemini_branch_uses_openai_compat_without_deepseek_extra_body(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = {
            "per_stage_providers": {
                "micro_falsifier": {"provider": "gemini", "model": "gemini-2.5-pro"}
            }
        }
        agent = _make_agent(monkeypatch, cfg, agent_name="micro_falsifier")
        assert agent._provider == "gemini"
        assert agent.model == "gemini-2.5-pro"

        fake_resp = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"findings": []}'),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=50),
        )
        agent.client = MagicMock()
        agent.client.chat.completions.create.return_value = fake_resp

        out = agent.call_llm("Audit section.", cache_prefix="ARTIFACTS")
        assert out == '{"findings": []}'
        kwargs = agent.client.chat.completions.create.call_args.kwargs
        assert "extra_body" not in kwargs
        assert kwargs["messages"][1]["content"] == "ARTIFACTS\n\nAudit section."

    def test_verifier_vision_capable_includes_anthropic_and_gemini(self) -> None:
        from src.agents.verifier import Verifier

        for provider in ("deepseek", "openai", "anthropic", "gemini"):
            v = Verifier.__new__(Verifier)
            v._provider = provider
            assert v._vision_capable() is True


# ---------------------------------------------------------------------------
# 3. Cost metering: Anthropic exclusive input_tokens + cache_creation_input_tokens
# ---------------------------------------------------------------------------


class TestAnthropicCostMeteringV7:
    PRICING = {
        "claude-sonnet-5-5": {
            "input": 2.0,
            "cache_write": 2.5,
            "cached_input": 0.1,
            "output": 10.0,
        },
        "claude-haiku-5-5": {
            "input": 0.1,
            "cache_write": 0.125,
            "cached_input": 0.01,
            "output": 0.5,
            "long_context_threshold": 100_000,
            "long_context": {
                "input": 0.5,
                "cache_write": 0.625,
                "cached_input": 0.05,
                "output": 2.5,
            },
        },
        "deepseek-flash": {
            "input": 0.15,
            "cached_input": 0.003,
            "output": 0.6,
        },
    }

    def test_extract_usage_captures_anthropic_cache_creation_and_normalizes_total_prompt(self) -> None:
        resp = SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=1_200,
                cache_creation_input_tokens=20_000,
                cache_read_input_tokens=50_000,
                output_tokens=800,
            )
        )
        u = extract_usage(resp, "writer_prose", "claude-sonnet-5-5", "anthropic")
        assert u.prompt_tokens == 71_200
        assert u.cache_creation_tokens == 20_000
        assert u.cached_prompt_tokens == 50_000
        assert u.completion_tokens == 800
        assert u.total_tokens == 72_000

    def test_anthropic_cost_meters_uncached_cache_write_and_cache_read_to_the_penny(self) -> None:
        resp = SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=10_000,         # uncached only from Anthropic SDK
                cache_creation_input_tokens=20_000,
                cache_read_input_tokens=80_000,
                output_tokens=2_000,
            )
        )
        u = extract_usage(resp, "writer_prose", "claude-sonnet-5-5", "anthropic")
        # Expected: 10k * $2.00 + 20k * $2.50 + 80k * $0.10 + 2k * $10.00 = $0.098
        expected = (10_000 * 2.0 + 20_000 * 2.5 + 80_000 * 0.1 + 2_000 * 10.0) / 1_000_000.0
        assert cost_usd(u, self.PRICING) == pytest.approx(expected, abs=1e-12)

    def test_anthropic_cache_write_defaults_to_1_25x_when_rate_omitted(self) -> None:
        pricing_no_cw = {
            "claude-sonnet-5-5": {"input": 2.0, "cached_input": 0.2, "output": 10.0}
        }
        resp = SimpleNamespace(
            usage=SimpleNamespace(
                input_tokens=0,
                cache_creation_input_tokens=100_000,
                cache_read_input_tokens=0,
                output_tokens=0,
            )
        )
        u = extract_usage(resp, "critic", "claude-sonnet-5-5", "anthropic")
        assert cost_usd(u, pricing_no_cw) == pytest.approx(0.25, abs=1e-12)

    def test_haiku_55_tiered_pricing_under_and_over_100k(self) -> None:
        short_u = extract_usage(
            SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=10_000,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=40_000,
                    output_tokens=2_000,
                )
            ),
            "writer_technical",
            "claude-haiku-5-5",
            "anthropic",
        )
        # Total input = 50k <= 100k -> base tier
        expected_short = (10_000 * 0.1 + 40_000 * 0.01 + 2_000 * 0.5) / 1_000_000.0
        assert cost_usd(short_u, self.PRICING) == pytest.approx(expected_short, abs=1e-12)

        long_u = extract_usage(
            SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=10_000,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=100_000,
                    output_tokens=2_000,
                )
            ),
            "writer_technical",
            "claude-haiku-5-5",
            "anthropic",
        )
        # Total input = 110k > 100k -> long_context tier
        expected_long = (10_000 * 0.5 + 100_000 * 0.05 + 2_000 * 2.5) / 1_000_000.0
        assert cost_usd(long_u, self.PRICING) == pytest.approx(expected_long, abs=1e-12)

    def test_deepseek_and_lsar_inclusive_semantics_preserved(self) -> None:
        ds = TokenUsage(
            agent="writer",
            model="deepseek-flash",
            provider="deepseek",
            prompt_tokens=100_000,
            completion_tokens=10_000,
            cached_prompt_tokens=60_000,
        )
        expected_ds = (40_000 * 0.15 + 60_000 * 0.003 + 10_000 * 0.6) / 1_000_000.0
        assert cost_usd(ds, self.PRICING) == pytest.approx(expected_ds, abs=1e-12)

        lsar = TokenUsage(
            agent="lsar:review",
            model="claude-sonnet-5-5",
            provider="anthropic",
            prompt_tokens=45_000,
            completion_tokens=15_000,
            cached_prompt_tokens=30_000,
        )
        expected_lsar = (15_000 * 2.0 + 30_000 * 0.1 + 15_000 * 10.0) / 1_000_000.0
        assert cost_usd(lsar, self.PRICING) == pytest.approx(expected_lsar, abs=1e-12)

    def test_checkpoint_recovery_preserves_provider_and_cache_creation(self, tmp_path: Path) -> None:
        (tmp_path / "checkpoint.json").write_text(
            json.dumps(
                {
                    "log": [
                        {
                            "agent": "writer_prose",
                            "model": "claude-sonnet-5-5",
                            "provider": "anthropic",
                            "prompt_tokens": 15000,
                            "completion_tokens": 500,
                            "cached_prompt_tokens": 10000,
                            "cache_creation_tokens": 3000,
                            "timestamp": "2026-12-11T00:00:00",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        rows = load_usage_from_checkpoint(str(tmp_path))
        assert len(rows) == 1
        assert rows[0].provider == "anthropic"
        assert rows[0].cache_creation_tokens == 3000
        s = summarize(rows, self.PRICING)
        assert s.cache_creation_tokens == 3000
        assert s.total_tokens == 15_500


# ---------------------------------------------------------------------------
# 4. V7 config profiles, style_pass skip, consistency_review disable
# ---------------------------------------------------------------------------


class TestV7ProfilesAndGates:
    @pytest.mark.parametrize(
        "rel_path",
        [
            "runs/v7_claude_default.yaml",
            "runs/v7_sonnet_deepseek.yaml",
            "runs/v7_sonnet_gemini.yaml",
            "runs/v7_deepseek_gemini.yaml",
            "runs/v7_deepseek_default.yaml",
        ],
    )
    def test_v7_profile_prices_every_routed_model_and_passes_preflight_paths(
        self, rel_path: str
    ) -> None:
        from src import preflight

        cfg = yaml.safe_load((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        assert cfg["v7"]["enabled"] is True
        assert cfg["v7"]["micro_falsifier"]["enabled"] is True
        assert cfg["pipeline"]["cost_budget_usd"] == 2.0
        assert cfg["pipeline"]["max_llm_calls"] == 400

        pricing = load_pricing(cfg)
        for stage, block in (cfg.get("per_stage_providers") or {}).items():
            resolved = resolve_provider_for_stage(stage, cfg)
            assert resolved.model in pricing, f"{rel_path}: unpriced model {resolved.model} for {stage}"
        cit_model = ((cfg.get("literature") or {}).get("citation_fidelity") or {}).get("model")
        if cit_model:
            assert cit_model in pricing

        problems, _ = preflight.configured_path_problems(cfg)
        assert problems == [], f"{rel_path} preflight path problems: {problems}"

    def test_style_pass_skips_when_frontier_prose_enabled(self, tmp_path: Path) -> None:
        from src.finalize import _run_style_pass

        (tmp_path / "paper.tex").write_text(r"\section{Introduction} Clean prose.", encoding="utf-8")
        cfg = {
            "per_stage_providers": {
                "writer_prose": {"provider": "anthropic", "model": "claude-sonnet-5-5"}
            },
            "verification": {
                "style_pass": {
                    "enabled": True,
                    "skip_for_frontier_prose": True,
                }
            },
        }
        ctx = _stub_ctx(tmp_path)
        record = _run_style_pass(ctx, cfg, str(tmp_path), lambda _m: None)
        assert record["ran"] is False
        assert "skip_for_frontier_prose" in record["why"]
        assert "claude-sonnet-5-5" in record["why"]
        assert (tmp_path / "style_pass.json").is_file()

    def test_consistency_review_auto_disabled_when_v7_micro_falsifier_enabled(self) -> None:
        from src.finalize import _post_write_consistency_review

        cfg = {
            "verification": {"consistency_review": {"enabled": True}},
            "v7": {"enabled": True, "micro_falsifier": {"enabled": True}},
        }
        tex, rec = _post_write_consistency_review(
            _stub_ctx(), cfg, "", r"\section{Results} Ok.", {}, {}, {}, lambda _m: None
        )
        assert rec["ran"] is False
        assert "v7.micro_falsifier" in rec["why"]
        assert tex == r"\section{Results} Ok."

    def test_haiku_55_thinking_disabled_flows_into_anthropic_stream_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = {
            "per_stage_providers": {
                "data_engineer": {
                    "provider": "anthropic",
                    "model": "claude-haiku-5-5",
                    "effort": "low",
                    "thinking": "disabled",
                }
            }
        }
        agent = _make_agent(monkeypatch, cfg, agent_name="data_engineer")
        agent.client = MagicMock()
        agent.client.messages.stream.return_value = _anthropic_stream_mock("print('ok')")

        assert agent.call_llm("Generate cleaning script.") == "print('ok')"
        kwargs = agent.client.messages.stream.call_args.kwargs
        assert kwargs["thinking"] == {"type": "disabled"}
        assert kwargs["output_config"] == {"effort": "low"}
        assert "temperature" not in kwargs

    def test_critic_v7_splits_static_head_into_cache_prefix(self) -> None:
        from src.agents.critic import Critic

        c = Critic.__new__(Critic)
        c.config = {"v7": {"enabled": True}}
        c._provider = "anthropic"
        captured: list[dict] = []
        c.call_llm = lambda msg, **kw: (captured.append({"msg": msg, **kw}) or "{}")  # type: ignore[method-assign]

        full_msg = "## Dataset Registry (YAML)\nreg\n\n## research_spec.json\n{}\n\n## data_report.json\n{}"
        c._call_critic_llm(full_msg, max_tokens=4096)
        assert len(captured) == 1
        assert captured[0]["cache_prefix"] == "## Dataset Registry (YAML)\nreg\n\n## research_spec.json\n{}"
        assert captured[0]["msg"].startswith("## data_report.json\n")

    def test_writer_v7_compacts_literature_abstracts_without_dropping_keys(self) -> None:
        from src.agents.writer import Writer

        w = Writer.__new__(Writer)
        w.config = {"v7": {"enabled": True}}
        lit = {
            "papers": [
                {
                    "paperId": "p1",
                    "title": "Test Study",
                    "authors": ["A", "B", "C", "D", "E", "F"],
                    "year": 2024,
                    "abstract": "word " * 200,
                    "extra_giant_blob": "x" * 5000,
                }
            ]
        }
        compact = w._compact_literature_for_v7(lit)
        assert compact["papers"][0]["paperId"] == "p1"
        assert len(compact["papers"][0]["authors"]) == 3
        assert len(compact["papers"][0]["abstract"]) <= 205
        assert "extra_giant_blob" not in compact["papers"][0]

    def test_critic_v7_compacts_literature_and_drops_filter_report_noise(self) -> None:
        from src.agents.critic import Critic

        lit = {
            "search_query": "math self-efficacy college",
            "novelty_evidence": {"n": 2},
            "retrieval": {"total": 10},
            "papers": [
                {
                    "citation_key": "bandura1997",
                    "title": "Self-Efficacy",
                    "authors": ["A", "B", "C", "D", "E"],
                    "year": 1997,
                    "venue": "Freeman",
                    "abstract": "a" * 600,
                    "raw_blob": "x" * 3000,
                }
            ],
            "filter_report": {
                "n_in": 10,
                "n_kept": 8,
                "n_dropped": 2,
                "reference_composition": {"band_met": True},
                "venue_quality": {"huge": "y" * 5000},
                "dropped": [{"title": "Off-domain noisy paper", "reason": "noise"}],
            },
        }
        compact = Critic._compact_literature_for_v7(lit)
        assert compact["search_query"] == "math self-efficacy college"
        assert len(compact["papers"][0]["authors"]) == 4
        assert len(compact["papers"][0]["abstract"]) <= 243
        assert "raw_blob" not in compact["papers"][0]
        assert "filter_report" not in compact
        assert compact["filter_report_summary"]["n_kept"] == 8
        assert compact["filter_report_summary"]["band_met"] is True
        assert "dropped" not in compact["filter_report_summary"]

    def test_anthropic_refusal_stop_reason_is_logged_to_ctx(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = {
            "per_stage_providers": {
                "critic": {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "low"}
            }
        }
        agent = _make_agent(monkeypatch, cfg, agent_name="critic")
        agent.client = MagicMock()
        final_msg = SimpleNamespace(
            content=[],
            stop_reason="refusal",
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=0,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
        )
        cm = MagicMock()
        cm.__enter__.return_value = SimpleNamespace(get_final_message=lambda: final_msg)
        cm.__exit__.return_value = False
        agent.client.messages.stream.return_value = cm

        out = agent.call_llm("Review results.")
        assert out == ""
        assert any("refusal" in str(entry.get("message", "")) for entry in agent.ctx.log)

    def test_critic_v7_compacts_oversized_errors_and_figure_curve_arrays(self) -> None:
        from src.agents.critic import Critic

        raw = {
            "errors": [{"stage": "roc", "error": "PlotContractError: " + "1, " * 5000}],
            "figures_metadata": [
                {"id": "pred_fig1", "fpr": [0.01 * i for i in range(200)], "title": "ROC"}
            ],
            "all_models": {"lr": {"auc": 0.81}},
        }
        compact = Critic._compact_results_for_v7(raw)
        assert len(compact["errors"][0]["error"]) < 700
        assert "truncated" in compact["errors"][0]["error"]
        assert compact["figures_metadata"][0]["fpr"] == "[200 numeric values omitted]"
        assert compact["figures_metadata"][0]["title"] == "ROC"
        assert compact["all_models"]["lr"]["auc"] == 0.81

    def test_haiku_55_auto_disables_thinking_on_small_max_tokens(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = {
            "per_stage_providers": {
                "writer": {
                    "provider": "anthropic",
                    "model": "claude-haiku-5-5",
                    "effort": "low",
                }
            }
        }
        agent = _make_agent(monkeypatch, cfg, agent_name="writer")
        agent.client = MagicMock()
        agent.client.messages.stream.return_value = _anthropic_stream_mock("rewritten")
        assert agent.call_llm("Rewrite sentence.", max_tokens=800) == "rewritten"
        kwargs = agent.client.messages.stream.call_args.kwargs
        assert kwargs["thinking"] == {"type": "disabled"}
