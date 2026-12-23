"""Unit tests for QMAR v2.0.0 sealed black-box subprocess integration in QMARS."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from qmars.env import get_env, sync_legacy_env
from src.cost import load_usage_from_lsar, summarize
from src.review_gate import ReviewGate


def test_qmar_home_three_way_env_resolution() -> None:
    env = {"QMAR_HOME": "/tmp/mock_qmar_v2"}
    assert get_env("QMAR_HOME", environ=env) == "/tmp/mock_qmar_v2"
    assert get_env("QMARS_LSAR_HOME", environ=env) == "/tmp/mock_qmar_v2"

    synced = sync_legacy_env(env)
    assert env["QMARS_LSAR_HOME"] == "/tmp/mock_qmar_v2"
    assert env["LSAR_HOME"] == "/tmp/mock_qmar_v2"
    assert "LSAR_HOME" in synced

    legacy_only = {"LSAR_HOME": "/tmp/legacy_lsar"}
    assert get_env("QMAR_HOME", environ=legacy_only) == "/tmp/legacy_lsar"
    sync_legacy_env(legacy_only)
    assert legacy_only["QMAR_HOME"] == "/tmp/legacy_lsar"
    assert legacy_only["QMARS_LSAR_HOME"] == "/tmp/legacy_lsar"


def test_review_gate_executes_qmar_v2_as_sealed_subprocess_and_enforces_veto(
    tmp_path: Path,
) -> None:
    fake_qmar_root = tmp_path / "qmar_repo"
    (fake_qmar_root / "qmar").mkdir(parents=True)
    (fake_qmar_root / "qmar" / "__main__.py").write_text("# mock entrypoint\n", encoding="utf-8")

    out_dir = tmp_path / "run_out"
    out_dir.mkdir(parents=True)
    pdf_path = out_dir / "paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 mock\n")

    cfg = {
        "llm_provider": "anthropic",
        "claude_backend": "cli",
        "review_gate": {
            "enabled": True,
            "venue": "PSYCHOLOGICAL_BULLETIN",
            "lsar_project_path": str(fake_qmar_root),
            "use_qmar_subprocess": True,
            "pass_threshold": 7.0,
            "dimension_floor": 6.5,
            "max_cycles": 1,
            "median_samples": 3,
        },
    }
    gate = ReviewGate(config=cfg, output_dir=out_dir)

    mock_qmar_report = {
        "schema_version": "qmar-gate-report/v2.0.0",
        "qmar_version": "2.0.0",
        "venue": "PSYCHOLOGICAL_BULLETIN",
        "track": "meta_analysis",
        "passed": False,
        "gate_status": "VETOED_EDITORIAL",
        "editorial_recommendation": "MAJOR_REVISION",
        "overall_score": 7.80,
        "forensics": {"status": "WARNING", "findings": []},
        "veto": {
            "cleared": False,
            "veto_reasons": [
                "0/3 draws voted ACCEPT/MINOR_REVISION (all 3 voted MAJOR_REVISION)",
                "Consensus blocking defect: STUDY_11_CONTRADICTION",
            ],
            "failed_dimension_floors": [
                {
                    "dimension_id": "substantive_necessity_and_nontriviality",
                    "score": 6.2,
                    "floor": 6.5,
                }
            ],
        },
        "mfrm": {
            "venue": "PSYCHOLOGICAL_BULLETIN",
            "venue_calibrated": True,
            "theta_hat": 7.62,
            "theta_lower90": 7.31,
            "venue_cutoff_tau": 7.25,
            "clears_cutoff": True,
            "calibration_source": "calibration/anchors_qmar_v2.yaml -> venues.PSYCHOLOGICAL_BULLETIN",
        },
        "scores": {
            "overall_score": 7.80,
            "recommendation": "MAJOR_REVISION",
            "dimensions": [
                {"name": "Relevance", "score": 8.0},
                {"name": "Novelty", "score": 6.2},
                {"name": "Methodological Rigor", "score": 7.6},
            ],
        },
        "review": {
            "strengths": ["Transparent CHE-RVE variance specification."],
            "weaknesses": ["Study 11 aggregate self-contradiction and missing Assink comparison."],
        },
    }

    def _fake_subprocess_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert kwargs.get("shell") is False
        assert "-m" in cmd and "qmar" in cmd and "review" in cmd
        cycle_idx = cmd.index("--output-dir") + 1
        c_dir = Path(cmd[cycle_idx])
        c_dir.mkdir(parents=True, exist_ok=True)
        (c_dir / "QMAR_Gate_Report.json").write_text(
            json.dumps(mock_qmar_report), encoding="utf-8"
        )
        (c_dir / "QMAR_Gate_Report.md").write_text("# QMAR v2 Gate Report\n", encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="{}", stderr="")

    with patch("src.review_gate.subprocess.run", side_effect=_fake_subprocess_run) as mock_run:
        rep = gate.run_lsar(pdf_path, cycle=1)
        assert rep is not None
        assert mock_run.call_count == 1
        # Verify `_maybe_median_sample` does not redundantly re-invoke QMAR v2
        sampled = gate._maybe_median_sample(rep, pdf_path, cycle=1)
        assert sampled is rep
        assert mock_run.call_count == 1

    # Despite numeric score 7.80 > 7.0, QMAR v2's non-compensatory veto MUST block passage!
    passed, diagnosis = gate.evaluate_gate(rep)
    assert passed is False
    assert diagnosis["qmar_gate_status"] == "VETOED_EDITORIAL"
    assert diagnosis["editorial_verdict"] == "MAJOR_REVISION"
    assert "substantive_necessity_and_nontriviality" in diagnosis["failing_dimensions"]
    assert len(diagnosis["veto_reasons"]) == 2


def test_cost_ledger_ingests_qmar_v2_zero_billed_subscription_usage(tmp_path: Path) -> None:
    cycle_dir = tmp_path / "lsar_review" / "cycle_1"
    cycle_dir.mkdir(parents=True)
    token_usage = {
        "n_calls": 3,
        "input_tokens": 42000,
        "output_tokens": 4800,
        "billed_cost_usd": 0.0,
        "estimated_api_equivalent_cost_usd": 0.132,
        "calls": [
            {
                "provider": "claude-cli",
                "model": "claude-sonnet-5-6",
                "actual_model": "claude-sonnet-5-6",
                "stage": "draw_1_referee_1_substantive_domain",
                "input_tokens": 14000,
                "output_tokens": 1600,
                "billing_mode": "subscription_included",
                "billed_cost_usd": 0.0,
                "estimated_api_equivalent_cost_usd": 0.044,
            },
            {
                "provider": "claude-cli",
                "model": "claude-sonnet-5-6",
                "actual_model": "claude-sonnet-5-6",
                "stage": "draw_2_referee_2_identification_econometrics",
                "input_tokens": 14000,
                "output_tokens": 1600,
                "billing_mode": "subscription_included",
                "billed_cost_usd": 0.0,
                "estimated_api_equivalent_cost_usd": 0.044,
            },
            {
                "provider": "claude-cli",
                "model": "claude-sonnet-5-6",
                "actual_model": "claude-sonnet-5-6",
                "stage": "draw_3_referee_3_forensic_reproducibility",
                "input_tokens": 14000,
                "output_tokens": 1600,
                "billing_mode": "subscription_included",
                "billed_cost_usd": 0.0,
                "estimated_api_equivalent_cost_usd": 0.044,
            },
        ],
    }
    (cycle_dir / "token_usage.json").write_text(json.dumps(token_usage), encoding="utf-8")

    records = load_usage_from_lsar(str(tmp_path))
    assert len(records) == 3
    summary = summarize(records, {})
    assert summary.cost_usd == 0.0
    assert summary.subscription_cli_calls == 3
    assert abs(summary.estimated_api_equivalent_cost_usd - 0.132) < 1e-6
