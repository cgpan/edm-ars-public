"""Phase 1i round-3 primary-analysis attribution.

Recorded r3 psy_els failed primary P3 because results.errors carried two
DISPLAY-producer refusals (psy_fig2_dif, psy_fig_a1_loadings: raw item label)
and the token matcher attributed one to the primary analysis. A failed
secondary display is not the primary analysis failing; the refusals stay
recorded as unrelated. A genuine analysis error that names the method still
fails the primary claim.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.release import _is_display_producer_error, primary_analysis_status

ROOT = Path(__file__).resolve().parents[1]
PSY_ELS = ROOT / "output" / "p1i_smoke_r3_psy_els_mathse_calibration_r1"


def test_recorded_psy_els_primary_analysis_passes() -> None:
    if not (PSY_ELS / "results.json").is_file():
        pytest.skip("the round-3 psy_els recorded cell is absent")
    spec = json.loads((PSY_ELS / "research_spec.json").read_text(encoding="utf-8"))
    results = json.loads((PSY_ELS / "results.json").read_text(encoding="utf-8"))
    status = primary_analysis_status(spec, results)
    assert status["method"] == "P3"
    assert status["failed"] is False, status["detail"]
    assert status["missing_keys"] == []
    assert status["error_keys"] == []
    assert status["run_errors"] == []
    assert len(status["unrelated_errors"]) == 2
    assert all("psy_fig" in message for message in status["unrelated_errors"])


def test_a_genuine_analysis_error_still_fails_the_primary() -> None:
    spec = {
        "primary_analysis": {
            "method": "P3",
            "result_keys": ["measurement_results.P3_cfa.fit"],
            "require_no_error": True,
        }
    }
    results = {
        "measurement_results": {"P3_cfa": {"fit": {"cfi": 0.9}}},
        "errors": ["P3_cfa failed: covariance matrix is not positive definite"],
    }
    status = primary_analysis_status(spec, results)
    assert status["failed"] is True
    assert status["run_errors"]
    assert "P3_cfa" in " ".join(status["run_errors"])


def test_a_display_error_mentioning_the_method_token_stays_unrelated() -> None:
    assert _is_display_producer_error(
        "psy_fig2_dif failed: item label looks like a raw variable code"
    )
    assert _is_display_producer_error("fig_pred_fig1 failed: no roc sidecar")
    assert _is_display_producer_error("table_main failed: number source absent")
    assert not _is_display_producer_error(
        "P3_cfa failed: covariance matrix is not positive definite"
    )
