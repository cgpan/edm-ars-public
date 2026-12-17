"""Offline verification of the Milestone M5 6-Domain QMARS Benchmark specification & release evaluator."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.v8_qmars_benchmark_runner import (
    BENCHMARK_CELLS,
    parse_candidate_map,
    resolve_cells,
    summarize_benchmark_suite,
)
from src.research.live_scan import SUPPORTED_DOMAINS
from src.venues import load_venue

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_six_domain_benchmark_cells_cover_all_subfields_venues_and_domain_transfer() -> None:
    assert len(BENCHMARK_CELLS) == 6
    ids = [c.cell_id for c in BENCHMARK_CELLS]
    assert ids == ["B1", "B2", "B3", "B4", "B5", "B6"]

    transfer_cells = [c for c in BENCHMARK_CELLS if c.is_non_education_transfer]
    assert [c.cell_id for c in transfer_cells] == ["B5", "B6"]
    assert {c.target_dataset for c in transfer_cells} == {"ESS_Round_6_2012", "Leiden_COVID19_EMA"}

    for cell in BENCHMARK_CELLS:
        assert cell.domain in SUPPORTED_DOMAINS
        vp = load_venue(cell.venue, REPO_ROOT / "data_registry" / "venues")
        assert vp.name == cell.venue
        assert len(cell.prompt) >= 120


def test_resolve_cells_and_summarize_release_criteria(tmp_path: Path) -> None:
    subset = resolve_cells("b5, b6")
    assert [c.cell_id for c in subset] == ["B5", "B6"]
    cmap = parse_candidate_map("B1:2,B5:3")
    assert cmap["B1"] == 2
    assert cmap["B2"] == 1
    assert cmap["B5"] == 3

    # Simulate a completed 6/6 benchmark root and check release criteria evaluator
    for idx, spec in enumerate(BENCHMARK_CELLS):
        c_root = tmp_path / f"{spec.cell_id.lower()}_{spec.venue.lower()}"
        cand_dir = c_root / "candidates" / f"candidate_01_{spec.cell_id.lower()}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        (c_root / "session_state.json").write_text(
            json.dumps(
                {
                    "confirmed_candidate_ids": [1],
                    "candidate_dirs": {"1": str(cand_dir)},
                }
            ),
            encoding="utf-8",
        )
        (c_root / "budget_ledger.json").write_text(
            json.dumps({"total_spend_usd": 0.45, "by_provider_usd": {"deepseek": 0.20, "anthropic": 0.25}}),
            encoding="utf-8",
        )
        (cand_dir / "run_status.json").write_text(
            json.dumps({"released": True, "protocol_sha256": f"{idx + 1}" * 64}),
            encoding="utf-8",
        )
        (cand_dir / "results.json").write_text(
            json.dumps(
                {
                    "protocol_sha256": f"{idx + 1}" * 64,
                    "replications_executed": 1900,
                    "empirical_illustration": {"dataset_id": spec.target_dataset},
                }
            ),
            encoding="utf-8",
        )
        (cand_dir / "v7_posthoc_falsifier_deepseek.json").write_text(
            json.dumps({"clean": True, "n_errors": 0}),
            encoding="utf-8",
        )
        # Allow 1 non-transfer cell (e.g. B3) to have 1 minor error -> 5/6 Sonnet CLEAN still meets >= 5/6 criterion!
        sonnet_clean = spec.cell_id != "B3"
        (cand_dir / "v7_posthoc_falsifier_anthropic.json").write_text(
            json.dumps({"clean": sonnet_clean, "n_errors": 0 if sonnet_clean else 1}),
            encoding="utf-8",
        )
        (cand_dir / "v8_methods_review_gate.json").write_text(
            json.dumps({"passed": True, "overall_median": 7.6}),
            encoding="utf-8",
        )

    summary = summarize_benchmark_suite(tmp_path)
    assert summary["all_release_criteria_met"] is True
    assert summary["n_released"] == 6
    assert summary["n_deepseek_clean"] == 6
    assert summary["n_sonnet_clean"] == 5
    assert summary["n_methods_gate_passed"] == 6
    assert summary["domain_transfer_b5_b6_clean"] is True
    assert (tmp_path / "benchmark_summary.json").is_file()
    assert (tmp_path / "benchmark_summary.md").is_file()


def test_v8_routing_profiles_enforce_provider_boundaries() -> None:
    import yaml

    ds_hk = yaml.safe_load((REPO_ROOT / "runs" / "v8_qmars_deepseek_haiku.yaml").read_text(encoding="utf-8"))
    cs_only = yaml.safe_load((REPO_ROOT / "runs" / "v8_qmars_claude_sonnet.yaml").read_text(encoding="utf-8"))

    ds_stages = ds_hk["qmars"]["stages"]
    cs_stages = cs_only["qmars"]["stages"]
    assert set(ds_stages) == set(cs_stages)

    for stage_name, cfg in ds_stages.items():
        assert cfg["model"] != "deepseek-v4-pro"
        if stage_name != "final_sonnet_cert":
            assert cfg["model"] in {"deepseek-flash", "claude-haiku-5-5"}
        else:
            assert cfg["model"] == "claude-sonnet-5-5"

    for stage_name, cfg in cs_stages.items():
        assert cfg["provider"] == "anthropic", f"{stage_name} must route to anthropic in v8_qmars_claude_sonnet.yaml"
        assert cfg["model"] in {"claude-sonnet-5-5", "claude-haiku-5-5"}


def test_sonnet_text_fallback_summary_and_kg_admission(tmp_path: Path) -> None:
    from src.findings_memory import admit_methodological_finding
    from tests.test_v8_m4_methods_gate_and_kg import _create_verified_methodological_study_dir

    cdir = tmp_path / "cand_clean"
    _create_verified_methodological_study_dir(cdir)
    (cdir / "v7_posthoc_falsifier_deepseek.json").unlink()
    (cdir / "paper.pdf").write_bytes(b"%PDF-1.4\n")
    (cdir / "v7_posthoc_falsifier_sonnet_text.json").write_text(
        json.dumps({"provider": "anthropic", "model": "claude-sonnet-5-5", "mode": "extracted_pdf_text", "clean": True, "n_errors": 0}),
        encoding="utf-8",
    )
    (cdir / "v7_posthoc_falsifier_anthropic.json").write_text(
        json.dumps({"provider": "anthropic", "model": "claude-sonnet-5-5", "mode": "native_pdf", "clean": True, "n_errors": 0}),
        encoding="utf-8",
    )

    mem_path = tmp_path / "kg_v2.yaml"
    ok, reasons, mem = admit_methodological_finding(mem_path, cdir, study_id="test_b5_fb")
    assert ok is True, reasons
    assert len(mem.get_methodological_studies()) == 1

    # Fail-closed check when native-PDF audit reports 1 error (like B2)
    (cdir / "v7_posthoc_falsifier_anthropic.json").write_text(
        json.dumps({"provider": "anthropic", "model": "claude-sonnet-5-5", "mode": "native_pdf", "clean": False, "n_errors": 1}),
        encoding="utf-8",
    )
    ok2, reasons2, _ = admit_methodological_finding(mem_path, cdir, study_id="test_b2_reject")
    assert ok2 is False
    assert any("v7_posthoc_falsifier_anthropic.json" in r for r in reasons2)

