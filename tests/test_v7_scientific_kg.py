"""Offline unit tests for V7 M4.2 Upgraded Scientific Knowledge Graph (FindingsMemory v2)."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.findings_memory import (
    SCHEMA_VERSION,
    FindingsMemory,
    RunEntry,
    VerifiedStudyNode,
    check_verified_study_admission,
)


def _write_run_dir(
    run_dir: Path,
    *,
    released: bool = True,
    terminal_state: str = "COMPLETED",
    unverified: bool = False,
    falsifier_clean: bool = True,
    unresolved_errors: int = 0,
    any_parse_error: bool = False,
    lsar_median: float | None = None,
    posthoc_clean: bool | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_status.json").write_text(
        json.dumps(
            {
                "released": released,
                "terminal_state": terminal_state,
                "unverified": unverified,
                "dataset_name": "hsls09_public",
                "task_type": "causal_soo",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "micro_falsifier_report.json").write_text(
        json.dumps(
            {
                "schema_version": "v7-micro-falsifier/1",
                "summary": {
                    "sections_audited": 8,
                    "falsifier_clean": falsifier_clean,
                    "total_unresolved_errors": unresolved_errors,
                    "any_parse_error": any_parse_error,
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "research_spec.json").write_text(
        json.dumps(
            {
                "task_type": "causal_soo",
                "dataset": "hsls09_public",
                "primary_method": "M2",
                "target_estimand_hint": "ATT",
                "research_question": "ATT of above-median math self-efficacy on college attendance",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "estimand": "ATT",
                "estimates": {
                    "M2": {
                        "estimand": "ATT",
                        "population": "treated-only common support (n=14,041)",
                        "point_estimate": 0.0394,
                        "se": 0.0067,
                        "ci_lower": 0.0257,
                        "ci_upper": 0.0527,
                    }
                },
                "sensitivity": {"e_value_point": 1.281, "e_value_ci": 1.218},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "review_report.json").write_text(
        json.dumps(
            {
                "overall_verdict": "PASS",
                "overall_quality_score": 8,
                "substantive_review": {
                    "rival_explanations": ["Unmeasured student motivation", "Wave-4 attrition"]
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "adaptive_probes.json").write_text(
        json.dumps(
            {
                "probes": {
                    "causal_tighter_caliper": {
                        "status": "ok",
                        "interpretation_note": "ATT=0.0394 unchanged under 0.10 SD caliper.",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    if lsar_median is not None:
        (run_dir / "v7_lsar_score.json").write_text(
            json.dumps({"overall_median": lsar_median}), encoding="utf-8"
        )
    if posthoc_clean is not None:
        (run_dir / "v7_posthoc_falsifier.json").write_text(
            json.dumps({"clean": posthoc_clean, "n_errors": 0 if posthoc_clean else 2}),
            encoding="utf-8",
        )
    return run_dir


class TestScientificKGv2:
    def test_backward_compatible_load_of_v1_memory_yaml(self, tmp_path: Path) -> None:
        v1_path = tmp_path / "memory.yaml"
        v1_payload = {
            "runs": [
                {
                    "run_id": "legacy_run_1",
                    "dataset": "hsls09_public",
                    "task_type": "prediction",
                    "outcome_variable": "X4EVRATNDCLG",
                    "predictor_set": ["X1SES", "X1TXMTSCOR"],
                    "best_model": "XGBoost",
                    "best_metric_value": 0.812,
                    "primary_metric": "roc_auc",
                    "verdict": "PASS",
                    "quality_score": 8,
                    "top_features": ["X1TXMTSCOR", "X1SES"],
                    "open_questions": ["Test calibration across SES quartiles"],
                    "research_question": "Predict college attendance",
                    "timestamp": "2026-10-01T00:00:00Z",
                }
            ],
            "knowledge_graph": {
                "studied_outcomes": {"X4EVRATNDCLG": ["legacy_run_1"]},
                "strong_predictors": {"X1TXMTSCOR": 1},
                "open_questions": ["Test calibration across SES quartiles"],
                "last_updated": "2026-10-01T00:00:00Z",
            },
        }
        v1_path.write_text(yaml.dump(v1_payload), encoding="utf-8")

        mem = FindingsMemory.load(str(v1_path))
        assert len(mem.runs) == 1
        assert mem.runs[0].run_id == "legacy_run_1"
        assert mem.verified_studies == []
        assert "X4EVRATNDCLG" in mem.get_studied_outcomes()

    def test_admission_guard_blocks_unreleased_dirty_and_unverified_runs(self, tmp_path: Path) -> None:
        mem_path = str(tmp_path / "memory.yaml")

        # 1. Unreleased run -> rejected
        d1 = _write_run_dir(tmp_path / "run_unreleased", released=False, falsifier_clean=True)
        ok, reasons, _ = FindingsMemory.admit_from_run_dir_atomic(mem_path, d1)
        assert ok is False
        assert any("not released" in r for r in reasons)

        # 2. Released but micro-falsifier dirty -> rejected
        d2 = _write_run_dir(
            tmp_path / "run_dirty", released=True, falsifier_clean=False, unresolved_errors=2
        )
        ok, reasons, _ = FindingsMemory.admit_from_run_dir_atomic(mem_path, d2)
        assert ok is False
        assert any("micro_falsifier not clean" in r for r in reasons)

        # 3. Released + micro-falsifier clean, but Critic UNVERIFIED -> rejected
        d3 = _write_run_dir(
            tmp_path / "run_unverified", released=True, unverified=True, falsifier_clean=True
        )
        ok, reasons, _ = FindingsMemory.admit_from_run_dir_atomic(mem_path, d3)
        assert ok is False
        assert any("unverified" in r for r in reasons)

        # 4. Released + micro-falsifier clean, but post-hoc falsifier dirty -> rejected
        d4 = _write_run_dir(
            tmp_path / "run_posthoc_dirty",
            released=True,
            falsifier_clean=True,
            posthoc_clean=False,
        )
        ok, reasons, _ = FindingsMemory.admit_from_run_dir_atomic(mem_path, d4)
        assert ok is False
        assert any("post-hoc falsifier not clean" in r for r in reasons)

        assert FindingsMemory.load(mem_path).verified_studies == []

    def test_clean_released_study_admitted_persisted_and_preserved_across_run_updates(
        self, tmp_path: Path
    ) -> None:
        mem_path = str(tmp_path / "memory.yaml")
        clean_dir = _write_run_dir(
            tmp_path / "v7_clean_causal_1",
            released=True,
            falsifier_clean=True,
            lsar_median=6.33,
            posthoc_clean=True,
        )
        ok, reasons, mem = FindingsMemory.admit_from_run_dir_atomic(
            mem_path,
            clean_dir,
            phase2_gap_links=["gap_sha_abc123"],
        )
        assert ok is True
        assert reasons == []
        assert len(mem.verified_studies) == 1

        node = mem.verified_studies[0]
        assert node.study_id == "v7_clean_causal_1"
        assert node.dataset == "hsls09_public"
        assert node.track == "empirical_causal_soo"
        assert node.estimand == "ATT"
        assert node.primary_estimate["value"] == 0.0394
        assert node.sensitivity["e_value_point"] == 1.281
        assert len(node.adaptive_probes) == 1
        assert node.lsar_median == 6.33
        assert "Unmeasured student motivation" in node.unresolved_threats
        assert "gap_sha_abc123" in node.phase2_gap_links

        # Recording a regular RunEntry atomically MUST preserve verified_studies
        entry = RunEntry(
            run_id="other_run_2",
            dataset="hsls09_public",
            task_type="prediction",
            outcome_variable="X4DROPOUT",
            predictor_set=["X1SES"],
            best_model="LogisticRegression",
            best_metric_value=0.79,
            primary_metric="roc_auc",
            verdict="PASS",
            quality_score=8,
            top_features=["X1SES"],
            open_questions=[],
            research_question="Predict dropout",
            timestamp="2026-12-12T00:00:00Z",
        )
        after = FindingsMemory.record_run_atomic(mem_path, entry)
        assert len(after.runs) == 1
        assert len(after.verified_studies) == 1
        assert after.verified_studies[0].study_id == "v7_clean_causal_1"

        # Update LSAR score atomically and check summary injection
        assert FindingsMemory.attach_lsar_score_atomic(mem_path, "v7_clean_causal_1", 6.5) is True
        reloaded = FindingsMemory.load(mem_path)
        assert reloaded.verified_studies[0].lsar_median == 6.5
        summary = reloaded.to_summary_str(dataset_name="hsls09_public")
        assert "Verified studies in Scientific KG" in summary
        assert "v7_clean_causal_1" in summary
        assert "LSAR=6.50" in summary

        raw_yaml = yaml.safe_load(Path(mem_path).read_text(encoding="utf-8"))
        assert raw_yaml["schema_version"] == SCHEMA_VERSION

    def test_add_verified_study_rejects_false_flags(self) -> None:
        mem = FindingsMemory("unused.yaml")
        node = VerifiedStudyNode(
            study_id="s1",
            dataset="d",
            track="empirical_causal_soo",
            task_type="causal_soo",
            estimand="ATT",
            population="pop",
            released=True,
            falsifier_clean=True,
        )
        assert mem.add_verified_study(node, released=False, falsifier_clean=True) is False
        assert mem.add_verified_study(node, released=True, falsifier_clean=False) is False
        assert mem.add_verified_study(node, released=True, falsifier_clean=True) is True
        assert len(mem.verified_studies) == 1

    def test_check_verified_study_admission_handles_missing_files(self) -> None:
        ok, reasons = check_verified_study_admission(None, None, require_posthoc_clean=True)
        assert ok is False
        assert len(reasons) == 3
