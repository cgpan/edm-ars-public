"""Phase 1d section 6 yield fixes: spec-contract reconciliation + Analyst retry.

Two of the four p1j no-manuscript cells are covered here:

* causal_itr r2 and x1mtheff_x4college r1 died with "results.json was not
  written and could not be parsed from LLM output": the analysis code exited 0
  without writing its contracted artifact, and the retry loop (which only
  looked at the exit code) never fired. The Analyst now classifies the contract
  violation and retries with a targeted message, recording analysis_retry.json.
* psy_hsls_matheff_invariance r2 aborted at pcc_07 because the refined
  research question promised a graded-response calibration the locked spec
  never declared. The ProblemFormulator now reverts the question to the locked
  spec when refinement adds an analysis the spec does not support.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.agents.analyst import Analyst
from src.config import load_config
from src.context import PipelineContext
from src.error_taxonomy import classify_analyst_contract
from src.spec_contract import (
    commitment_hits,
    reconcile_refined_research_question,
    unsupported_commitments,
    write_reconciliation_record,
)

CONFIG_PATH = str(Path(__file__).parent.parent / "config.yaml")

_DATA_REPORT = {
    "dataset": "hsls09_public",
    "original_n": 100,
    "analytic_n": 80,
    "n_train": 64,
    "n_test": 16,
    "outcome_variable": "X3TGPAMAT",
    "outcome_type": "continuous",
    "class_balance": None,
    "n_predictors_raw": 2,
    "n_predictors_encoded": 2,
    "missingness_summary": {},
    "variables_flagged": [],
    "validation_passed": True,
    "warnings": [],
}

_RESEARCH_SPEC = {
    "research_question": "Can prior achievement predict math GPA?",
    "outcome_variable": "X3TGPAMAT",
    "outcome_type": "continuous",
    "predictor_set": [{"variable": "X1TXMTSC", "rationale": "prior achievement"}],
}

_VALID_RESULTS = {
    "best_model": "XGBoost",
    "best_metric_value": 0.82,
    "primary_metric": "AUC",
    "all_models": {"XGBoost": {"auc": 0.82, "rmse": 0.4}},
    "top_features": [{"feature": "X1TXMTSC", "shap_mean_abs": 0.2}],
    "subgroup_performance": {},
    "figures_generated": [],
    "tables_generated": [],
    "errors": [],
    "warnings": [],
}

_FENCE = chr(96) * 3
_CODE = _FENCE + "python\n# analysis\n" + _FENCE


def _make_agent(tmp_path: Path) -> Analyst:
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="data/raw/nonexistent.csv",
        output_dir=str(tmp_path),
        max_revision_cycles=2,
    )
    config = load_config(CONFIG_PATH)
    with patch("anthropic.Anthropic"):
        agent = Analyst(ctx, "analyst", config)
    agent._build_user_message = MagicMock(return_value="analysis task")
    return agent


def _ok(stdout: str = "analysis complete") -> dict[str, Any]:
    return {"returncode": 0, "stdout": stdout, "stderr": ""}


_LOCKED_INVARIANCE = {
    "task_type": "psychometrics",
    "research_question": (
        "Do the HSLS:09 mathematics self-efficacy and utility scales measure "
        "the same constructs equivalently across student sex and socioeconomic "
        "status?"
    ),
    "method_battery": ["P1", "P2", "P3", "P5", "P6"],
}


def test_refined_rq_promising_an_undeclared_analysis_is_reverted() -> None:
    refined = {
        "research_question": (
            "What is the graded-response calibration of each item, and do the "
            "items function equivalently across sex and SES?"
        ),
        "design_memo": "keep me",
    }
    reconciled, record = reconcile_refined_research_question(_LOCKED_INVARIANCE, refined)
    assert record is not None
    assert record["action"] == "reverted_research_question_to_locked_spec"
    assert any(
        v["description"] == "a calibration analysis" for v in record["violations"]
    )
    assert reconciled["research_question"] == _LOCKED_INVARIANCE["research_question"]
    assert reconciled["design_memo"] == "keep me"


def test_refined_rq_inside_the_locked_spec_is_kept() -> None:
    refined = {
        "research_question": (
            "Do the seven items function equivalently across student sex and "
            "the lowest versus highest SES quintile?"
        )
    }
    reconciled, record = reconcile_refined_research_question(_LOCKED_INVARIANCE, refined)
    assert record is None
    assert reconciled["research_question"] == refined["research_question"]


def test_no_locked_spec_means_no_reconciliation() -> None:
    refined = {"research_question": "What is the calibration of the model?"}
    reconciled, record = reconcile_refined_research_question(None, refined)
    assert record is None
    assert reconciled is refined


def test_commitment_hits_and_unsupported_commitments() -> None:
    hits = commitment_hits("Test whether the model is well calibrated.")
    assert [h["description"] for h in hits] == ["a calibration analysis"]
    unsupported = unsupported_commitments(
        "Test the calibration and the moderation.", {"method_battery": ["P1"]}
    )
    assert {u["description"] for u in unsupported} == {
        "a calibration analysis",
        "a moderation / interaction analysis",
    }


def test_reconciliation_record_is_written(tmp_path: Path) -> None:
    path = write_reconciliation_record(
        str(tmp_path), {"action": "reverted_research_question_to_locked_spec"}
    )
    assert path is not None
    assert json.loads(Path(path).read_text())["action"].startswith("reverted")


def test_contract_retry_recovers_missing_results_json(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)
    agent.call_llm = MagicMock(side_effect=[_CODE, _CODE])
    attempts = {"n": 0}

    def _execute(code: str, **kwargs: Any) -> dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _ok()
        (tmp_path / "results.json").write_text(json.dumps(_VALID_RESULTS))
        return _ok()

    agent.execute_code = MagicMock(side_effect=_execute)
    result = agent.run(data_report=_DATA_REPORT, research_spec=_RESEARCH_SPEC)

    assert result["best_model"] == "XGBoost"
    assert agent.call_llm.call_count == 2
    record = json.loads((tmp_path / "analysis_retry.json").read_text())
    assert record["classification"] == "recovered"
    assert record["recovered"] is True
    assert record["attempts"][0]["results_state"] == "ok"
    assert (tmp_path / "results.json").exists()


def test_contract_retry_exhausts_and_fails_honestly(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)
    agent.call_llm = MagicMock(
        side_effect=[_CODE] * (1 + agent.CONTRACT_RETRIES)
    )
    agent.execute_code = MagicMock(return_value=_ok())
    result = agent.run(data_report=_DATA_REPORT, research_spec=_RESEARCH_SPEC)

    assert agent.call_llm.call_count == 1 + agent.CONTRACT_RETRIES
    record = json.loads((tmp_path / "analysis_retry.json").read_text())
    assert record["classification"] == "missing_results_json"
    assert record["recovered"] is False
    assert result["all_models"] == {}
    assert any("missing_results_json" in e for e in result["errors"])


def test_contract_retry_recovers_invalid_results_json(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)
    agent.call_llm = MagicMock(side_effect=[_CODE, _CODE])
    attempts = {"n": 0}

    def _execute(code: str, **kwargs: Any) -> dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            (tmp_path / "results.json").write_text("{not valid json")
            return _ok()
        (tmp_path / "results.json").write_text(json.dumps(_VALID_RESULTS))
        return _ok()

    agent.execute_code = MagicMock(side_effect=_execute)
    result = agent.run(data_report=_DATA_REPORT, research_spec=_RESEARCH_SPEC)
    assert result["best_model"] == "XGBoost"
    record = json.loads((tmp_path / "analysis_retry.json").read_text())
    assert record["recovered"] is True


def test_no_contract_retry_when_results_are_written_first_time(
    tmp_path: Path,
) -> None:
    agent = _make_agent(tmp_path)

    def _execute(code: str, **kwargs: Any) -> dict[str, Any]:
        (tmp_path / "results.json").write_text(json.dumps(_VALID_RESULTS))
        return _ok()

    agent.call_llm = MagicMock(return_value=_CODE)
    agent.execute_code = MagicMock(side_effect=_execute)
    result = agent.run(data_report=_DATA_REPORT, research_spec=_RESEARCH_SPEC)
    assert result["best_model"] == "XGBoost"
    assert agent.call_llm.call_count == 1
    assert not (tmp_path / "analysis_retry.json").exists()


def test_results_artifact_state_classifies_missing_and_invalid(
    tmp_path: Path,
) -> None:
    agent = _make_agent(tmp_path)
    assert agent._results_artifact_state()[0] == "missing"
    (tmp_path / "results.json").write_text("{bad")
    assert agent._results_artifact_state()[0] == "invalid"
    (tmp_path / "results.json").write_text(json.dumps({"best_model": "x"}))
    state, data = agent._results_artifact_state()
    assert state == "ok" and data == {"best_model": "x"}


def test_contract_fix_message_names_the_classification_and_keys(
    tmp_path: Path,
) -> None:
    agent = _make_agent(tmp_path)
    message = agent._build_contract_fix_message(_CODE, "missing", 1)
    assert "results.json" in message
    assert "best_model" in message
    assert "attempt 1/2" in message
    assert "python code block" in message


def test_analyst_contract_classification_codes() -> None:
    assert classify_analyst_contract("missing").code == "missing_results_json"
    assert classify_analyst_contract("invalid").code == "invalid_results_json"
    assert classify_analyst_contract("weird").code == "unusable_results_json"
