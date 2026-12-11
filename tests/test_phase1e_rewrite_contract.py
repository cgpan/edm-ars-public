"""Phase 1e section 2.4: the single rewrite contract (offline tests).

Every test here injects a fake model and a fake judge: no network, no API key.
The contract is what every LLM rewriter (sentence, consistency, citation,
style pass) must use, so these rules are the release gate for prose repairs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.rewrite_contract import (
    MIN_LENGTH_RATIO,
    PLACEHOLDER_OPEN,
    append_rewrite_log,
    make_deepseek_judge,
    parse_judge_payload,
    protect,
    rewrite_with_contract,
    unmask,
    validate_rewrite,
)

ORIGINAL = (
    r"The model achieved an AUC of 0.84 (95% CI [0.78, 0.91]) for X1MTHEFF "
    r"(Figure 2; see \val{results.auc} and \textcite{smith2020})."
)
CLEAN_JUDGE = {
    "claims_added": [],
    "claims_dropped": [],
    "claims_strengthened": [],
}


def _accepted_rewrite(masked: str) -> str:
    return masked.replace("achieved an AUC of", "showed discrimination at")


class TestProtect:
    def test_every_locked_token_becomes_one_placeholder(self) -> None:
        masked, mapping = protect(ORIGINAL)
        assert PLACEHOLDER_OPEN == "\u27e6"
        assert "\u27e6" in masked
        assert "0.84" not in masked
        assert "X1MTHEFF" not in masked
        assert "results.auc" not in masked
        assert "smith2020" not in masked
        assert "Figure 2" not in masked
        assert len(mapping) == 8
        # unmask is the exact inverse.
        assert unmask(masked, mapping) == ORIGINAL

    def test_protect_is_deterministic_and_reuses_one_index_per_token(self) -> None:
        masked_a, mapping_a = protect("A count of 12 and 12.")
        masked_b, mapping_b = protect("A count of 12 and 12.")
        assert masked_a == masked_b
        assert mapping_a == mapping_b
        assert masked_a.count("\u27e60\u27e7") == 2


class TestValidate:
    def test_clean_rewrite_is_accepted(self) -> None:
        masked, mapping = protect(ORIGINAL)
        ok, reasons = validate_rewrite(
            ORIGINAL, masked, _accepted_rewrite(masked), mapping
        )
        assert ok, reasons

    def test_dropped_placeholder_is_rejected(self) -> None:
        masked, mapping = protect(ORIGINAL)
        rewritten = _accepted_rewrite(masked).replace("\u27e61\u27e7", "")
        ok, reasons = validate_rewrite(ORIGINAL, masked, rewritten, mapping)
        assert not ok
        assert any("placeholder multiset" in reason for reason in reasons)

    def test_new_digit_outside_a_placeholder_is_rejected(self) -> None:
        masked, mapping = protect("The estimate is \u27e60\u27e7.")
        ok, reasons = validate_rewrite(
            "The estimate is \u27e60\u27e7.",
            masked,
            "The estimate is \u27e60\u27e7 with p 0.05.",
            mapping,
        )
        assert not ok
        assert any("digits outside" in reason for reason in reasons)

    def test_new_proper_noun_is_rejected(self) -> None:
        masked, mapping = protect("The model fit the data.")
        ok, reasons = validate_rewrite(
            "The model fit the data.",
            masked,
            "The RandomForest model fit the data.",
            mapping,
        )
        assert not ok
        assert any("proper noun" in reason for reason in reasons)

    def test_new_causal_verb_is_rejected(self) -> None:
        masked, mapping = protect("Self-efficacy is associated with achievement.")
        ok, reasons = validate_rewrite(
            "Self-efficacy is associated with achievement.",
            masked,
            "Self-efficacy causes achievement.",
            mapping,
        )
        assert not ok
        assert any("causal verb" in reason for reason in reasons)

    def test_assistant_text_is_rejected(self) -> None:
        masked, mapping = protect("The estimate is stable.")
        ok, reasons = validate_rewrite(
            "The estimate is stable.",
            masked,
            "I need to flag that the estimate is stable.",
            mapping,
        )
        assert not ok
        assert any("assistant text" in reason for reason in reasons)

    def test_two_sentences_are_rejected_in_sentence_mode(self) -> None:
        masked, mapping = protect("The estimate is stable across groups.")
        ok, reasons = validate_rewrite(
            "The estimate is stable across groups.",
            masked,
            "The estimate is stable. It holds across groups.",
            mapping,
        )
        assert not ok
        assert any("more than one sentence" in reason for reason in reasons)

    def test_length_outside_50_to_120_percent_is_rejected(self) -> None:
        masked, mapping = protect(
            "The primary estimate is positive and stable across the two samples."
        )
        ok, reasons = validate_rewrite(
            "The primary estimate is positive and stable across the two samples.",
            masked,
            "Positive.",
            mapping,
        )
        assert not ok
        assert any("%" in reason for reason in reasons)

    def test_multiset_exception_is_opt_in_only(self) -> None:
        masked, mapping = protect("A claim \u27e60\u27e7 and another claim here.")
        dropped = "A claim with another claim here."
        ok, _reasons = validate_rewrite(
            "A claim \u27e60\u27e7 and another claim here.",
            masked,
            dropped,
            mapping,
            allow_multiset_change=True,
        )
        assert ok


class TestRewriteWithContract:
    def test_accepts_only_with_an_empty_equivalence_judgement(self) -> None:
        result = rewrite_with_contract(
            ORIGINAL,
            llm_call=_accepted_rewrite,
            judge_call=lambda original, rewritten: CLEAN_JUDGE,
            log_path=None,
        )
        assert result["accepted"] is True
        assert result["attempts"] == 1
        assert result["judge"] == CLEAN_JUDGE
        assert unmask(result["text"], result["mapping"]) != ORIGINAL

    def test_judge_claim_rejects_and_keeps_the_original(self) -> None:
        result = rewrite_with_contract(
            ORIGINAL,
            llm_call=_accepted_rewrite,
            judge_call=lambda original, rewritten: {
                "claims_added": ["a causal claim"],
                "claims_dropped": [],
                "claims_strengthened": [],
            },
            max_attempts=1,
        )
        assert result["accepted"] is False
        assert result["text"] == ORIGINAL
        assert any("judge:" in reason for reason in result["rejection_reasons"])

    def test_no_judge_fails_closed_unless_explicitly_allowed(self) -> None:
        rejected = rewrite_with_contract(
            ORIGINAL, llm_call=_accepted_rewrite, judge_call=None
        )
        assert rejected["accepted"] is False
        assert any(
            "judge did not run" in reason for reason in rejected["rejection_reasons"]
        )
        allowed = rewrite_with_contract(
            ORIGINAL,
            llm_call=_accepted_rewrite,
            judge_call=None,
            allow_missing_judge=True,
        )
        assert allowed["accepted"] is True

    def test_model_failure_keeps_the_original(self) -> None:
        def boom(_masked: str) -> str:
            raise RuntimeError("provider down")

        result = rewrite_with_contract(ORIGINAL, llm_call=boom)
        assert result["accepted"] is False
        assert result["text"] == ORIGINAL
        assert "provider down" in result["rejection_reasons"][0]

    def test_retries_and_logs_every_attempt(self, tmp_path: Path) -> None:
        log_path = tmp_path / "rewrites.json"
        attempts = {"n": 0}

        def flaky(masked: str) -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return "I need to flag a mismatch."
            return _accepted_rewrite(masked)

        result = rewrite_with_contract(
            ORIGINAL,
            llm_call=flaky,
            judge_call=lambda original, rewritten: CLEAN_JUDGE,
            max_attempts=2,
            log_path=log_path,
        )
        assert result["accepted"] is True
        assert result["attempts"] == 2
        payload = json.loads(log_path.read_text(encoding="utf-8"))
        assert len(payload["attempts"]) == 2
        assert payload["attempts"][0]["accepted"] is False
        assert payload["attempts"][1]["accepted"] is True

    def test_append_rewrite_log_accumulates(self, tmp_path: Path) -> None:
        path = tmp_path / "rewrites.json"
        append_rewrite_log(path, {"kind": "global_edit", "accepted": True})
        append_rewrite_log(path, {"kind": "sentence", "accepted": False})
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert [entry["kind"] for entry in payload["attempts"]] == [
            "global_edit",
            "sentence",
        ]


class TestJudge:
    def test_parse_payload_tolerates_a_code_fence(self) -> None:
        fence = chr(96) * 3
        fenced = (
            "Here is the JSON.\n"
            + fence
            + "json\n"
            + '{"claims_added": [], "claims_dropped": ["one"], '
            + '"claims_strengthened": []}\n'
            + fence
        )
        parsed = parse_judge_payload(fenced)
        assert parsed["claims_dropped"] == ["one"]
        assert parsed["claims_added"] == []

    def test_parse_payload_flags_unparseable_output(self) -> None:
        parsed = parse_judge_payload("not json at all")
        assert parsed["claims_added"]  # a judge failure must not read as clean

    def test_deepseek_judge_uses_temperature_zero(self) -> None:
        calls: list[dict] = []

        class _Completions:
            def create(self, **kwargs: object) -> object:
                calls.append(dict(kwargs))
                message = type("Message", (), {"content": json.dumps(CLEAN_JUDGE)})()
                choice = type("Choice", (), {"message": message})()
                return type("Completion", (), {"choices": [choice]})()

        chat = type("Chat", (), {"completions": _Completions()})()
        client = type("Client", (), {"chat": chat})()
        judge = make_deepseek_judge("deepseek-flash", client=client)
        result = judge("original sentence", "rewritten sentence")
        assert result["claims_added"] == []
        assert calls and calls[0]["temperature"] == 0
        assert calls[0]["model"] == "deepseek-flash"
        assert len(calls[0]["messages"]) == 2


def test_min_length_ratio_matches_the_owner_contract() -> None:
    assert MIN_LENGTH_RATIO == 0.50
