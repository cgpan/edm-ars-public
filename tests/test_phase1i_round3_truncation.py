"""Phase 1i round-3: analyst code-generation truncation continuation.

Round-2 ho_itr: the analyst code-generation reply was cut off at the
16,000-token ceiling (run_status.truncation record: stage REVISING,
stop_reason=length, used=true, retried=false) and the partial code was
executed as the answer, so required displays were never recorded.

The analyst now calls _call_llm_for_code for every code-generation request:
on a provider truncation it asks once for the missing tail, joins the pieces
with balanced fences, marks the truncation record replaced-by-retry, and only
falls back to the partial text (used-record intact) when the continuation
fails - in which case the release keeps blocking on truncated_output.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from src.agents.analyst import Analyst
from src.agents.base import TruncatedResponseError

FENCE = chr(96) * 3

PARTIAL_CODE = (
    FENCE + "python\n"
    "import json\n"
    "results = {}\n"
    "for model in models:\n"
    "    results[model] = fit(model)\n"
)
CONTINUATION_CODE = (
    "json.dump(results, open('results.json','w'))\n"
    + FENCE
)


def _truncation(partial: str) -> TruncatedResponseError:
    return TruncatedResponseError(
        "truncated",
        provider="deepseek",
        model="deepseek-flash",
        max_tokens=16000,
        stop_reason="length",
        partial_text=partial,
    )


def _analyst() -> Analyst:
    analyst = object.__new__(Analyst)
    analyst.agent_name = "Analyst"
    analyst.ctx = SimpleNamespace(
        log=[],
        truncation_records=[
            {
                "agent": "Analyst",
                "stage": "PipelineState.REVISING",
                "stop_reason": "length",
                "used": True,
                "disposition": "truncated_output_used",
                "retried": False,
                "replaced_by_retry": False,
            }
        ],
    )
    return analyst


class TestTruncationContinuation:
    def test_a_cut_off_code_answer_is_continued_once(self) -> None:
        analyst = _analyst()
        calls: list[dict] = []

        def fake_call_llm(message, **kwargs):
            calls.append({"message": message, **kwargs})
            if len(calls) == 1:
                raise _truncation(PARTIAL_CODE)
            return CONTINUATION_CODE

        analyst.call_llm = fake_call_llm
        combined = analyst._call_llm_for_code("Generate the analysis", max_tokens=16000)

        assert len(calls) == 2
        assert calls[0]["on_truncation"] == "raise"
        assert calls[1]["on_truncation"] == "raise"
        assert "cut off at the token ceiling" in calls[1]["message"]
        assert "json.dump(results" in combined
        code = Analyst._extract_code_block(combined)
        assert "for model in models:" in code
        assert "json.dump(results" in code
        assert combined.count(FENCE) % 2 == 0
        record = analyst.ctx.truncation_records[0]
        assert record["used"] is False
        assert record["retried"] is True
        assert record["replaced_by_retry"] is True
        assert record["disposition"] == "truncated_output_replaced"
        assert any(
            "continued a cut-off code answer" in entry["message"]
            for entry in analyst.ctx.log
        )

    def test_a_failed_continuation_keeps_the_used_record(self) -> None:
        analyst = _analyst()

        def fake_call_llm(message, **kwargs):
            raise _truncation(PARTIAL_CODE)

        analyst.call_llm = fake_call_llm
        result = analyst._call_llm_for_code("Generate the analysis", max_tokens=16000)
        assert result == PARTIAL_CODE
        record = analyst.ctx.truncation_records[0]
        assert record["used"] is True
        assert record["retried"] is False
        assert record["replaced_by_retry"] is False
        assert any(
            "continuation failed" in entry["message"] for entry in analyst.ctx.log
        )

    def test_a_cut_off_json_answer_is_continued_and_parsable(self) -> None:
        analyst = _analyst()
        partial = (
            FENCE + "python\n"
            "payload = {'best_model': 'XGBoost'}\n"
            + FENCE
            + "\n"
            + FENCE + "json\n"
            '{"best_model": "XGBoost", "all_models": {"XGBoost": {"auc": 0.8'
        )
        calls: list[str] = []

        def fake_call_llm(message, **kwargs):
            calls.append(message)
            if len(calls) == 1:
                raise _truncation(partial)
            return '}}}\n' + FENCE

        analyst.call_llm = fake_call_llm
        combined = analyst._call_llm_for_code("Return results.json", max_tokens=16000)
        parsed = json.loads(Analyst._extract_json_block(combined))
        assert parsed["best_model"] == "XGBoost"
        assert parsed["all_models"]["XGBoost"]["auc"] == 0.8
        assert analyst.ctx.truncation_records[0]["replaced_by_retry"] is True

    def test_the_join_balances_an_unclosed_fence(self) -> None:
        joined = Analyst._join_code_continuation(
            FENCE + "python\nx = 1\n", "y = 2\n"
        )
        assert joined.count(FENCE) % 2 == 0
        assert "x = 1" in joined and "y = 2" in joined
        assert FENCE not in Analyst._extract_code_block(joined)

    def test_the_code_generation_call_sites_use_the_continuation_helper(self) -> None:
        import inspect

        source = inspect.getsource(Analyst)
        assert source.count("_call_llm_for_code(") >= 5
        assert "self.call_llm(fix_message, max_tokens=16000)" not in source
        assert "self.call_llm(user_message, max_tokens=16000)" not in source
