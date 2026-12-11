"""Metering the spend that used to be invisible (audit issue 11).

Two gaps, both of which made a run look cheaper than it was:

* the review gate's revision call went straight to the provider SDK and wrote
  nothing to the ledger;
* LSAR measured its own calls and wrote them to disk, and EDM-ARS never read
  that file -- so up to three reviews per cycle were missing from
  run_cost.json and from the cost_budget_usd check.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.cost import (
    TokenUsage,
    load_pricing,
    load_usage,
    load_usage_best,
    load_usage_from_lsar,
    summarize,
)


def _lsar_row(**overrides: object) -> dict:
    row = {
        "provider": "anthropic",
        "model": "claude-sonnet-5-5",
        "stage": "review",
        "prompt_tokens": 45_000,
        "completion_tokens": 15_000,
        "cached_prompt_tokens": 30_000,
    }
    row.update(overrides)
    return row


def _write_lsar_cycle(root: Path, cycle: int, rows: list[dict]) -> None:
    cycle_dir = root / "lsar_review" / f"cycle_{cycle}"
    cycle_dir.mkdir(parents=True, exist_ok=True)
    (cycle_dir / "token_usage.json").write_text(json.dumps(rows), encoding="utf-8")


class TestLsarIngestion:
    def test_rows_are_read_from_every_cycle(self, tmp_path: Path) -> None:
        _write_lsar_cycle(tmp_path, 1, [_lsar_row()])
        _write_lsar_cycle(tmp_path, 2, [_lsar_row(stage="scoring")])
        usages = load_usage_from_lsar(str(tmp_path))
        assert len(usages) == 2
        assert {u.agent for u in usages} == {"lsar:review", "lsar:scoring"}
        assert usages[0].model == "claude-sonnet-5-5"

    def test_no_review_directory_is_empty_not_an_error(self, tmp_path: Path) -> None:
        assert load_usage_from_lsar(str(tmp_path)) == []

    def test_a_corrupt_file_is_skipped(self, tmp_path: Path) -> None:
        cycle_dir = tmp_path / "lsar_review" / "cycle_1"
        cycle_dir.mkdir(parents=True)
        (cycle_dir / "token_usage.json").write_text("{not json")
        assert load_usage_from_lsar(str(tmp_path)) == []

    def test_lsar_rows_are_added_to_the_run_total(self, tmp_path: Path) -> None:
        (tmp_path / "token_usage.jsonl").write_text(
            json.dumps(
                TokenUsage(
                    agent="writer",
                    model="deepseek-v4-pro",
                    provider="deepseek",
                    prompt_tokens=1000,
                    completion_tokens=500,
                ).to_dict()
            )
            + "\n"
        )
        _write_lsar_cycle(tmp_path, 1, [_lsar_row()])
        usages = load_usage_best(str(tmp_path))
        assert len(usages) == 2
        assert {u.agent for u in usages} == {"writer", "lsar:review"}

    def test_an_lsar_only_run_is_still_counted(self, tmp_path: Path) -> None:
        _write_lsar_cycle(tmp_path, 1, [_lsar_row()])
        assert len(load_usage_best(str(tmp_path))) == 1
        assert load_usage(str(tmp_path)) == []

    def test_the_reviewer_is_priced_when_a_rate_exists(self, tmp_path: Path) -> None:
        _write_lsar_cycle(tmp_path, 1, [_lsar_row()])
        config = {
            "pricing": {
                "currency": "USD",
                "per_million_tokens": {
                    "claude-sonnet-5-5": {
                        "input": 2.0,
                        "cached_input": 0.2,
                        "output": 10.0,
                    }
                },
            }
        }
        pricing = load_pricing(config)
        summary = summarize(load_usage_best(str(tmp_path)), pricing)
        assert summary.unpriced_models == []
        # 15k uncached input @ $2 + 30k cached @ $0.20 + 15k output @ $10
        expected = (15_000 * 2.0 + 30_000 * 0.2 + 15_000 * 10.0) / 1_000_000
        assert summary.cost_usd == pytest.approx(expected, rel=1e-9)

    def test_an_unpriced_reviewer_model_is_null_not_zero(self, tmp_path: Path) -> None:
        _write_lsar_cycle(tmp_path, 1, [_lsar_row(model="some-new-model")])
        summary = summarize(load_usage_best(str(tmp_path)), {})
        assert summary.cost_usd is None
        assert summary.unpriced_models == ["some-new-model"]


class TestGateRevisionMetering:
    def _gate(self, tmp_path: Path) -> object:
        from src.review_gate import ReviewGate

        return ReviewGate(
            config={"review_gate": {"revision_max_tokens": 100}},
            output_dir=tmp_path,
            log_fn=lambda _m: None,
        )

    def test_an_openai_shaped_response_is_metered(self, tmp_path: Path) -> None:
        gate = self._gate(tmp_path)
        response = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=40),
            choices=[SimpleNamespace(message=SimpleNamespace(content="revised"))],
        )
        usages = load_usage(str(tmp_path))
        gate._record_gate_usage(response)  # type: ignore[attr-defined]
        usages = load_usage(str(tmp_path))
        assert len(usages) == 1
        assert usages[0].agent == "review_gate_revision"
        assert usages[0].prompt_tokens == 120
        assert usages[0].completion_tokens == 40

    def test_an_anthropic_shaped_response_is_metered(self, tmp_path: Path) -> None:
        gate = self._gate(tmp_path)
        response = SimpleNamespace(
            usage=SimpleNamespace(input_tokens=200, output_tokens=60),
        )
        gate._record_gate_usage(response)  # type: ignore[attr-defined]
        usages = load_usage(str(tmp_path))
        assert usages[0].prompt_tokens == 200
        assert usages[0].completion_tokens == 60

    def test_a_response_without_usage_does_not_raise(self, tmp_path: Path) -> None:
        gate = self._gate(tmp_path)
        gate._record_gate_usage(SimpleNamespace())  # type: ignore[attr-defined]
        usages = load_usage(str(tmp_path))
        assert len(usages) == 1
        assert usages[0].prompt_tokens == 0
