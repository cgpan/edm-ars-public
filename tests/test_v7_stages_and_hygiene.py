"""Offline unit tests for V7 M4.4 Stage Extraction, prose_checks.py Audit, and All-Flash DeepSeek Config."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from src.findings_memory import FindingsMemory
from src.stages.prose_checks_audit import audit_prose_checks, classify_prose_check_function
from src.stages.v7_hooks import (
    filter_v7_skills,
    run_stage5_prewrite_compilers_hook,
    run_stage7_scientific_kg_admission_hook,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV7StageHooks:
    def test_filter_v7_skills_noop_when_disabled_and_prunes_when_enabled(self) -> None:
        skills = [
            SimpleNamespace(name="r-bridge-execution"),
            SimpleNamespace(name="bibtex-from-literature-context"),
            SimpleNamespace(name="acm-acmart-sigconf-template"),
            SimpleNamespace(name="hsls09-variable-registry"),
        ]
        # Disabled -> exact identity
        out_off = filter_v7_skills(
            config={"v7": {"enabled": False}},
            task_type="causal_soo",
            agent_name="writer_prose",
            skills=skills,
        )
        assert out_off == skills

        # Enabled on journal run -> drops r-bridge & acm template, keeps bibtex & variable registry
        out_on = filter_v7_skills(
            config={
                "v7": {"enabled": True, "claim_ledger": {"enabled": True, "lean_skills": True}},
                "writer": {"venue": "AERA_OPEN"},
            },
            task_type="causal_soo",
            agent_name="writer_prose",
            skills=skills,
        )
        assert [s.name for s in out_on] == [
            "bibtex-from-literature-context",
            "hsls09-variable-registry",
        ]

    def test_stage5_prewrite_hook_noop_when_v7_disabled(self) -> None:
        logs: list[str] = []
        ctx = SimpleNamespace(output_dir="/tmp/unused", errors=[])
        ds, cl = run_stage5_prewrite_compilers_hook(
            ctx=ctx, config={"v7": {"enabled": False}}, log_fn=logs.append
        )
        assert ds is None and cl is None
        assert logs == []

    def test_stage7_scientific_kg_admission_hook_enforces_fail_closed_gate(self, tmp_path: Path) -> None:
        mem_path = str(tmp_path / "memory.yaml")
        mem = FindingsMemory(mem_path)
        run_dir = tmp_path / "clean_run"
        run_dir.mkdir()
        (run_dir / "run_status.json").write_text(
            json.dumps(
                {
                    "released": True,
                    "terminal_state": "COMPLETED",
                    "unverified": False,
                    "dataset_name": "hsls09_public",
                    "task_type": "causal_soo",
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "micro_falsifier_report.json").write_text(
            json.dumps(
                {
                    "summary": {
                        "falsifier_clean": True,
                        "total_unresolved_errors": 0,
                        "any_parse_error": False,
                    }
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "research_spec.json").write_text(
            json.dumps({"task_type": "causal_soo", "primary_method": "M2"}), encoding="utf-8"
        )
        (run_dir / "results.json").write_text(
            json.dumps({"estimates": {"M2": {"estimand": "ATT", "point_estimate": 0.04}}}),
            encoding="utf-8",
        )

        ctx = SimpleNamespace(output_dir=str(run_dir), errors=[])
        logs: list[str] = []
        admitted, reasons, updated = run_stage7_scientific_kg_admission_hook(
            ctx=ctx,
            config={"v7": {"enabled": True, "scientific_kg": {"enabled": True}}},
            findings_memory=mem,
            log_fn=logs.append,
        )
        assert admitted is True
        assert reasons == []
        assert len(updated.verified_studies) == 1
        assert updated.verified_studies[0].study_id == "clean_run"


class TestProseChecksHygieneAuditAndDeepSeekFlashProfile:
    def test_prose_checks_ast_audit_separates_structural_from_legacy_semantic_regexes(self) -> None:
        report = audit_prose_checks(REPO_ROOT / "src" / "prose_checks.py", claude_m3_gate_verified=False)
        assert report["total_lines"] > 15_000
        s = report["summary"]
        assert s["n_structural_invariants"] >= 10
        assert s["n_legacy_batches"] >= 8
        assert s["legacy_semantic_regex_lines"] > 5_000
        # Zero batches retired before Claude verifies M3 exit gate
        for batch in report["legacy_semantic_batches"]:
            assert batch["retirement_status"] == "held_pending_claude_m3_gate"
            assert batch["v7_replacement"]
        # Key structural invariants stay classified as structural_invariant
        for fn in (
            "number_spacing_findings",
            "software_version_findings",
            "pipeline_vocabulary_findings",
            "citation_subject_findings",
            "collect_release_text_findings",
        ):
            tier, _ = classify_prose_check_function(fn)
            assert tier == "structural_invariant"

    def test_deepseek_default_profile_uses_all_flash_and_enables_m4_flags(self) -> None:
        cfg = yaml.safe_load((REPO_ROOT / "runs" / "v7_deepseek_default.yaml").read_text(encoding="utf-8"))
        assert cfg["v7"]["dataset_memory"]["enabled"] is True
        assert cfg["v7"]["scientific_kg"]["enabled"] is True
        for stage, block in (cfg.get("per_stage_providers") or {}).items():
            assert block.get("model") == "deepseek-flash", f"{stage} should use deepseek-flash"
        for role, model in (cfg.get("models") or {}).items():
            assert model == "deepseek-flash", f"models.{role} should use deepseek-flash"

    def test_claude_gate_runner_evaluates_exit_criteria_deterministically(self, tmp_path: Path) -> None:
        from scripts.v7_claude_gate_runner import evaluate_gate_from_dirs

        dirs: list[tuple[str, Path]] = []
        for idx in range(5):
            rdir = tmp_path / f"cell_{idx}"
            rdir.mkdir()
            (rdir / "run_status.json").write_text(json.dumps({"released": True}), encoding="utf-8")
            (rdir / "run_cost.json").write_text(json.dumps({"cost_usd": 1.25}), encoding="utf-8")
            (rdir / "micro_falsifier_report.json").write_text(
                json.dumps({"summary": {"falsifier_clean": True}}), encoding="utf-8"
            )
            is_clean = idx < 4  # 4/5 = 80% clean -> meets threshold
            (rdir / "v7_posthoc_falsifier.json").write_text(
                json.dumps({"clean": is_clean, "n_errors": 0 if is_clean else 1}), encoding="utf-8"
            )
            (rdir / "v7_posthoc_falsifier_deepseek.json").write_text(
                json.dumps({"clean": is_clean, "n_errors": 0 if is_clean else 1}), encoding="utf-8"
            )
            if is_clean:
                (rdir / "v7_lsar_score.json").write_text(
                    json.dumps({"overall_median": 6.25}), encoding="utf-8"
                )
            dirs.append((f"cell_{idx}", rdir))

        rep = evaluate_gate_from_dirs(dirs, require_cross_family=True)
        assert rep["gate_passed"] is True
        assert rep["falsifier_clean_rate"] == 0.8
        assert rep["lsar_median"] == 6.25
        assert rep["median_cost_usd"] == 1.25
        assert rep["prose_checks_retirement_eligible"] is True
