"""Truncated LLM output must not be read as a complete answer (audit issue 7).

No provider client in this repository read a stop/finish reason before this
change, so a response cut off at the token ceiling was indistinguishable from
a finished one. A 287-byte paper.tex once shipped as COMPLETED on exactly
that failure.

These tests drive `BaseAgent.call_llm` through each provider branch with a
fake client that reports a stop reason, and assert the three things that
matter: the truncation is detected, it is recorded where the run can see it,
and the caller is told.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from src.agents.base import (
    TRUNCATION_ERROR_PREFIX,
    TruncatedResponseError,
    extract_stop_reason,
    is_truncated,
)
from src.context import PipelineContext


class _Usage:
    input_tokens = 10
    output_tokens = 5
    prompt_tokens = 10
    completion_tokens = 5
    cached_tokens = 0
    prompt_cache_hit_tokens = 0


class _Message:
    def __init__(self, text: str) -> None:
        self.content = text


class _Choice:
    def __init__(self, text: str, finish_reason: str | None) -> None:
        self.message = _Message(text)
        self.finish_reason = finish_reason


class _OpenAIResponse:
    def __init__(self, text: str, finish_reason: str | None) -> None:
        self.choices = [_Choice(text, finish_reason)]
        self.usage = _Usage()


class _Block:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _AnthropicMessage:
    def __init__(self, text: str, stop_reason: str | None) -> None:
        self.content = [_Block(text)]
        self.stop_reason = stop_reason
        self.usage = _Usage()


def _agent(provider: str, client: Any) -> Any:
    """A BaseAgent whose provider, client and context are already wired."""
    from src.agents.base import BaseAgent

    class _Agent(BaseAgent):
        def run(self, **kwargs: Any) -> dict:  # pragma: no cover - not called
            return {}

    ctx = PipelineContext(
        dataset_name="d",
        raw_data_path="r",
        output_dir="/tmp/does-not-exist-truncation",
    )
    agent = _Agent.__new__(_Agent)
    agent.ctx = ctx
    agent.agent_name = "Writer"
    agent.config = {}
    agent._provider = provider
    agent.client = client
    agent.model = "fake-model"
    agent.max_tokens = 100
    agent.temperature = 0.0
    agent.skills = []
    agent.system_prompt = "sys"
    agent._prompt_capture_dir = None
    agent._executor = MagicMock()
    return agent


class TestStopReasonExtraction:
    def test_openai_finish_reason(self) -> None:
        resp = _OpenAIResponse("x", "length")
        assert extract_stop_reason(resp, resp.choices[0]) == "length"

    def test_anthropic_stop_reason(self) -> None:
        assert extract_stop_reason(_AnthropicMessage("x", "max_tokens")) == "max_tokens"

    def test_absent_reason_is_none(self) -> None:
        assert extract_stop_reason(_OpenAIResponse("x", None), _Choice("x", None)) is None

    def test_non_string_reason_is_unknown_not_a_truncation(self) -> None:
        # A MagicMock attribute must not impersonate a stop reason.
        assert extract_stop_reason(MagicMock()) is None

    @pytest.mark.parametrize("reason", ["length", "max_tokens", "MAX_TOKENS"])
    def test_truncation_reasons(self, reason: str) -> None:
        assert is_truncated(reason)

    @pytest.mark.parametrize("reason", ["stop", "end_turn", "tool_use", "", None])
    def test_non_truncation_reasons(self, reason: Any) -> None:
        assert not is_truncated(reason)


class TestRecordPolicy:
    """The default: record precisely and return what the model did write."""

    @pytest.mark.parametrize("provider", ["openai", "deepseek"])
    def test_openai_family_truncation_is_recorded(self, provider: str) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _OpenAIResponse(
            "partial answer", "length"
        )
        agent = _agent(provider, client)
        out = agent.call_llm("q")
        assert out == "partial answer"
        assert len(agent.ctx.errors) == 1
        message = agent.ctx.errors[0]
        assert message.startswith(TRUNCATION_ERROR_PREFIX)
        assert "fake-model" in message
        assert "100-token ceiling" in message
        assert "'length'" in message

    def test_anthropic_truncation_is_recorded(self) -> None:
        client = MagicMock()
        stream = MagicMock()
        stream.__enter__.return_value = stream
        stream.get_final_message.return_value = _AnthropicMessage("cut", "max_tokens")
        client.messages.stream.return_value = stream
        agent = _agent("anthropic", client)
        out = agent.call_llm("q")
        assert out == "cut"
        assert agent.ctx.errors and "max_tokens" in agent.ctx.errors[0]

    def test_a_normal_stop_is_silent(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _OpenAIResponse("done", "stop")
        agent = _agent("openai", client)
        assert agent.call_llm("q") == "done"
        assert agent.ctx.errors == []

    def test_unknown_stop_reason_is_silent(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _OpenAIResponse("done", None)
        agent = _agent("openai", client)
        assert agent.call_llm("q") == "done"
        assert agent.ctx.errors == []


class TestRaisePolicy:
    def test_raise_carries_the_partial_text(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _OpenAIResponse("half", "length")
        agent = _agent("deepseek", client)
        with pytest.raises(TruncatedResponseError) as excinfo:
            agent.call_llm("q", on_truncation="raise")
        exc = excinfo.value
        assert exc.partial_text == "half"
        assert exc.stop_reason == "length"
        assert exc.model == "fake-model"
        assert exc.max_tokens == 100
        # Recorded before it was raised, so an uncaught truncation still
        # leaves the reason in the run's own error list.
        assert len(agent.ctx.errors) == 1

    def test_raise_does_not_fire_on_a_complete_answer(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _OpenAIResponse("done", "stop")
        agent = _agent("deepseek", client)
        assert agent.call_llm("q", on_truncation="raise") == "done"

    def test_bad_policy_is_a_programming_error(self) -> None:
        agent = _agent("openai", MagicMock())
        with pytest.raises(ValueError, match="on_truncation"):
            agent.call_llm("q", on_truncation="ignore")


class TestWriterRecovery:
    def test_writer_keeps_partial_text_instead_of_dying(self) -> None:
        """The Writer is the one stage that can use an incomplete answer."""
        from src.agents.writer import Writer

        agent = _agent("deepseek", MagicMock())
        agent.agent_name = "Writer"
        agent.call_llm = MagicMock(  # type: ignore[method-assign]
            side_effect=TruncatedResponseError(
                "cut",
                provider="deepseek",
                model="fake-model",
                max_tokens=100,
                stop_reason="length",
                partial_text="\\documentclass{acmart} body",
            )
        )
        out = Writer._call_llm_recovering(agent, "prompt")  # type: ignore[attr-defined]
        assert out == "\\documentclass{acmart} body"

    def test_writer_asks_for_the_raise(self) -> None:
        from src.agents.writer import Writer

        agent = _agent("deepseek", MagicMock())
        agent.call_llm = MagicMock(return_value="ok", )  # type: ignore[method-assign]
        Writer._call_llm_recovering(agent, "prompt", max_tokens=7)  # type: ignore[attr-defined]
        agent.call_llm.assert_called_once_with(  # type: ignore[attr-defined]
            "prompt", on_truncation="raise", max_tokens=7
        )


class TestReleaseIntegration:
    """A truncation is visible to the release decision, not just to a log."""

    def test_truncation_is_its_own_signal(self) -> None:
        # Phase 1h section 3 (J27): the single canonical fail-closed list is
        # the default policy. It carries the codes the shipped Phase 1d config
        # promoted -- truncated_output among them -- so with no caller policy a
        # used truncation blocks. (Before 1h the default list was only
        # battery_error, which made the shipped config's own list do the work.)
        # A caller that still passes an explicit legacy policy omitting the
        # code gets the old report-only behaviour, pinned below.
        from src.release import (
            SIGNAL_TRUNCATED_OUTPUT,
            decide_release,
        )

        d = decide_release(truncation_count=2)
        assert [s.code for s in d.signals] == [SIGNAL_TRUNCATED_OUTPUT]
        assert "2 LLM responses" in d.reason
        assert d.released is False
        assert d.status == "blocked"

        legacy = decide_release(
            truncation_count=2, policy={"fail_closed_on": []}
        )
        assert legacy.released is True
        assert legacy.status == "advisory"

    def test_truncation_can_be_promoted(self) -> None:
        from src.release import SIGNAL_TRUNCATED_OUTPUT, decide_release

        d = decide_release(
            truncation_count=1,
            policy={"fail_closed_on": [SIGNAL_TRUNCATED_OUTPUT]},
        )
        assert d.released is False
