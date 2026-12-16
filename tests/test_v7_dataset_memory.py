"""Offline unit & integration tests for V7 M4.1 Verified Dataset Semantic Cache."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.dataset_memory import (
    SCHEMA_VERSION,
    DatasetMemory,
    compute_cache_key,
    filter_verified_claims,
    format_cached_facts_for_call2,
    reconstruct_design_from_cache,
)


def _sample_design(verified_ok: bool = True) -> dict[str, Any]:
    return {
        "rel_data_file": "timss2023/bsgusaz8.sav",
        "filename": "bsgusaz8.sav",
        "is_sav": True,
        "temporal_order": ["wave1"],
        "call1_subset": {"variable": "IDCNTRY", "value": "840"},
        "unit_of_analysis": "grade_8_student",
        "id_variable": "IDSTUD",
        "cluster_id_variable": "IDSCHOOL",
        "documented_primary_weight": "TOTWGT",
        "documented_weights": {"TOTWGT", "SENWGT"},
        "documented_replicate_design": {"method": "JRR", "zone": "JKZONE", "rep": "JKREP"},
        "all_pv_vars": {"BSMMAT01", "BSMMAT02"},
        "tier3_exact": {"IDSTUD", "TOTWGT", "SENWGT", "JKZONE", "JKREP"},
        "verified_claims": {
            "unit_of_analysis": {
                "value": "grade_8_student",
                "citation_check": {"ok": verified_ok, "document": "user_guide.pdf", "locator": "p.12"},
            },
            "weights": {
                "primary": "TOTWGT",
                "citation_check": {"ok": verified_ok, "document": "user_guide.pdf", "locator": "p.45"},
            },
            "unverified_hallucination": {
                "value": "bogus_claim",
                "citation_check": {"ok": False, "reason": "quote not found"},
            },
        },
        "formula_fallback_used": False,
        "dataset_title": {"short": "TIMSS 2023 G8 USA"},
        "source_citation": "IEA TIMSS 2023",
    }


def _sample_registry_and_spec() -> tuple[dict[str, Any], dict[str, Any]]:
    registry = {
        "variables": {
            "BSBM19A": {
                "label": "I usually do well in mathematics",
                "type": "ordinal",
                "confidence": "documented",
                "provenance": {"source": "codebook.pdf", "locator": "p.10"},
                "missing_codes": [{"code": 9}],
                "pct_missing": 2.4,
                "reverse_coded": False,
            },
            "BSBM19B": {
                "label": "Mathematics is more difficult for me than for many of my classmates",
                "type": "ordinal",
                "confidence": "documented",
                "provenance": {"source": "codebook.pdf", "locator": "p.10"},
                "missing_codes": [{"code": 9}],
                "pct_missing": 2.8,
                "reverse_coded": True,
            },
            "UNVERIFIED_GUESS": {
                "label": "Made up LLM guess",
                "type": "continuous",
                "confidence": "unverified",
                "provenance": {"source": "llm_guess"},
            },
            "DEAD_COL": {
                "label": "Empty survey item",
                "type": "ordinal",
                "confidence": "file_declaration",
                "provenance": {"source": "file_declaration", "file": "bsgusaz8.sav"},
                "pct_missing": 99.7,
            },
        }
    }
    spec = {
        "task_type": "psychometrics",
        "reverse_coded_items": ["BSBM19B"],
    }
    return registry, spec


def _sample_reader_output() -> dict[str, Any]:
    return {
        "files": [
            {
                "filename": "bsgusaz8.sav",
                "relative_path": "timss2023/bsgusaz8.sav",
                "variables": [
                    {"name": "IDSTUD", "type": "numeric"},
                    {"name": "IDSCHOOL", "type": "numeric"},
                    {"name": "TOTWGT", "type": "numeric"},
                    {"name": "SENWGT", "type": "numeric"},
                    {"name": "BSBM19A", "type": "numeric"},
                    {"name": "BSBM19B", "type": "numeric"},
                ],
            }
        ]
    }


class TestDatasetMemoryKeyingAndAdmission:
    def test_cache_key_changes_on_any_raw_doc_or_subset_change(self) -> None:
        raw_a = [{"path": "data.sav", "sha256": "aaa111", "size_bytes": 100, "mode": "full_sha256"}]
        raw_b = [{"path": "data.sav", "sha256": "aaa112", "size_bytes": 100, "mode": "full_sha256"}]
        docs_a = {"guide.pdf": "ddd111"}
        docs_b = {"guide.pdf": "ddd112"}

        k1, _, _ = compute_cache_key(raw_a, docs_a, subset={"variable": "IDCNTRY", "value": "840"})
        k2, _, _ = compute_cache_key(raw_b, docs_a, subset={"variable": "IDCNTRY", "value": "840"})
        k3, _, _ = compute_cache_key(raw_a, docs_b, subset={"variable": "IDCNTRY", "value": "840"})
        k4, _, _ = compute_cache_key(raw_a, docs_a, subset={"variable": "IDCNTRY", "value": "392"})
        k5, _, _ = compute_cache_key(raw_a, docs_a, subset=None)

        assert len({k1, k2, k3, k4, k5}) == 5

    def test_only_host_verified_claims_and_variables_are_persisted(self, tmp_path: Path) -> None:
        dm = DatasetMemory(tmp_path / "cache")
        raw_fp = [{"path": "timss2023/bsgusaz8.sav", "sha256": "rawsha1"}]
        doc_hashes = {"user_guide.pdf": "docsha1"}
        reg, spec = _sample_registry_and_spec()

        entry = dm.record_verified_atomic(
            raw_fp,
            doc_hashes,
            design=_sample_design(verified_ok=True),
            registry=reg,
            spec=spec,
            subset={"variable": "IDCNTRY", "value": "840"},
            question_sha256="q1sha",
            question="Math confidence invariance in TIMSS 2023 USA",
        )
        assert entry["schema_version"] == SCHEMA_VERSION
        # Verified claims kept; unverified claim strictly stripped
        assert "unit_of_analysis" in entry["verified_claims"]
        assert "weights" in entry["verified_claims"]
        assert "unverified_hallucination" not in entry["verified_claims"]
        # Verified variable descriptions + reverse coding + dead vars recorded; unverified guess excluded
        assert "BSBM19A" in entry["verified_variables"]
        assert "BSBM19B" in entry["verified_variables"]
        assert "UNVERIFIED_GUESS" not in entry["verified_variables"]
        assert "BSBM19B" in entry["reverse_coding_maps"]
        assert "BSBM19A" not in entry["reverse_coding_maps"]
        assert "DEAD_COL" in entry["dead_variables"]

        # Exact hash lookup hits; modified hash misses (fail-closed)
        hit = dm.lookup(raw_fp, doc_hashes, subset={"variable": "IDCNTRY", "value": "840"})
        assert hit is not None
        assert hit["cache_key"] == entry["cache_key"]
        assert dm.lookup([{"path": "timss2023/bsgusaz8.sav", "sha256": "different"}], doc_hashes) is None

    def test_reconstruct_design_validates_live_headers_and_merges_across_questions(
        self, tmp_path: Path
    ) -> None:
        dm = DatasetMemory(tmp_path / "cache")
        raw_fp = [{"path": "timss2023/bsgusaz8.sav", "sha256": "rawsha1"}]
        doc_hashes = {"user_guide.pdf": "docsha1"}
        reg1, spec1 = _sample_registry_and_spec()
        dm.record_verified_atomic(
            raw_fp, doc_hashes, design=_sample_design(), registry=reg1, spec=spec1, question_sha256="q1"
        )
        # Second question adds a newly verified variable + a dead variable
        reg2 = {
            "variables": {
                "BSBM20A": {
                    "label": "I enjoy learning mathematics",
                    "type": "ordinal",
                    "confidence": "documented",
                    "provenance": {"source": "codebook.pdf", "locator": "p.11"},
                    "pct_missing": 3.1,
                }
            }
        }
        merged = dm.record_verified_atomic(
            raw_fp,
            doc_hashes,
            design=_sample_design(),
            registry=reg2,
            dead_variables=["DEAD_VAR_2"],
            question_sha256="q2",
        )
        assert "BSBM19A" in merged["verified_variables"]
        assert "BSBM20A" in merged["verified_variables"]
        assert set(merged["dead_variables"]) >= {"DEAD_COL", "DEAD_VAR_2"}
        assert len(merged["questions_seen"]) == 2

        rebuilt = reconstruct_design_from_cache(merged, _sample_reader_output())
        assert rebuilt is not None
        assert rebuilt["documented_primary_weight"] == "TOTWGT"
        assert rebuilt["cluster_id_variable"] == "IDSCHOOL"
        assert rebuilt["_reconstructed_from_dataset_memory"] is True

        # Fail-closed: if live file drops TOTWGT, reconstruction returns None
        broken_reader = _sample_reader_output()
        broken_reader["files"][0]["variables"] = [
            v for v in broken_reader["files"][0]["variables"] if v["name"] != "TOTWGT"
        ]
        assert reconstruct_design_from_cache(merged, broken_reader) is None

        # Call 2 prompt formatting surfaces verified facts, reverse-coding, and dead vars
        block = format_cached_facts_for_call2(merged)
        assert "TOTWGT" in block
        assert "DEAD_VAR_2" in block
        assert "BSBM19B" in block

    def test_seed_from_real_timss2023_stage_dir_if_present(self, tmp_path: Path) -> None:
        stage_dir = Path("output/p1j_r125_gen_timss2023_g8_usa_mathconf_stage")
        if not (stage_dir / "dataset_stage_report.json").is_file():
            pytest.skip("TIMSS 2023 stage fixture not present in workspace")
        dm = DatasetMemory(tmp_path / "timss_cache")
        seeded = dm.seed_from_stage_dir(stage_dir)
        assert seeded is not None
        assert seeded["schema_version"] == SCHEMA_VERSION
        assert seeded["raw_file_sha256"]
        assert seeded["doc_file_sha256"]
        assert len(seeded["verified_claims"]) >= 1
        assert len(seeded["verified_variables"]) >= 1
        # Verify lookup hits with exact hashes from dataset_stage_report.json
        rep = json.loads((stage_dir / "dataset_stage_report.json").read_text(encoding="utf-8"))
        hit = dm.lookup(rep["data_files"], rep["doc_hashes"], subset=rep.get("cli_subset"))
        assert hit is not None
        assert hit["cache_key"] == seeded["cache_key"]

    def test_filter_verified_claims_rejects_unverified_entries(self) -> None:
        raw = {
            "ok_claim": {"value": 1, "citation_check": {"ok": True, "document": "doc.pdf"}},
            "bad_claim": {"value": 2, "citation_check": {"ok": False}},
            "bare_claim": {"value": 3},
            "list_claim": [
                {"name": "PV1", "citation_check": {"ok": True, "document": "doc.pdf"}},
                {"name": "PV_BAD", "citation_check": {"ok": False}},
            ],
        }
        filtered = filter_verified_claims(raw)
        assert set(filtered.keys()) == {"ok_claim", "list_claim"}
        assert len(filtered["list_claim"]) == 1
        assert filtered["list_claim"][0]["name"] == "PV1"


class TestDatasetStageMemoryIntegration:
    def test_second_question_skips_call1_via_verified_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prove run_dataset_stage skips Call 1 (0 design LLM calls) on cache hit."""
        from src import dataset_stage as ds

        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        data_file = raw_dir / "survey.csv"
        data_file.write_text(
            "IDSTUD,IDSCHOOL,WT,ITEM1,ITEM2,OUT1\n"
            + "\n".join(f"{i},{i%5},1.0,{(i%4)+1},{((i+1)%4)+1},{i%2}" for i in range(1, 41))
            + "\n",
            encoding="utf-8",
        )
        doc_file = raw_dir / "codebook.txt"
        doc_file.write_text(
            "Study Design Guide\n"
            "Unit of analysis: grade 8 student.\n"
            "Student ID is IDSTUD and school cluster ID is IDSCHOOL.\n"
            "Primary sampling weight is WT.\n"
            "ITEM1 measures math confidence (1=agree to 4=disagree).\n"
            "ITEM2 measures math anxiety (1=agree to 4=disagree).\n"
            "OUT1 is binary math proficiency.\n",
            encoding="utf-8",
        )

        # Pre-seed the DatasetMemory with verified Call-1 design for exact (raw, doc) hashes
        corpus = ds.dataset_docs.load_documents([str(doc_file)], base_dir=raw_dir)
        doc_hashes = corpus.hashes()
        raw_fp = ds._fingerprint_data_files([str(data_file)], raw_dir)
        cache_dir = tmp_path / "dm_cache"
        dm = DatasetMemory(cache_dir)
        dm.record_verified_atomic(
            raw_fp,
            doc_hashes,
            design={
                "rel_data_file": "survey.csv",
                "filename": "survey.csv",
                "is_sav": False,
                "temporal_order": ["wave1"],
                "call1_subset": None,
                "unit_of_analysis": "grade 8 student",
                "id_variable": "IDSTUD",
                "cluster_id_variable": "IDSCHOOL",
                "documented_primary_weight": "WT",
                "documented_weights": {"WT"},
                "documented_replicate_design": None,
                "all_pv_vars": set(),
                "tier3_exact": {"IDSTUD", "WT"},
                "verified_claims": {
                    "unit_of_analysis": {
                        "value": "grade 8 student",
                        "citation_check": {"ok": True, "document": "codebook.txt", "locator": "L2"},
                    }
                },
                "formula_fallback_used": False,
                "dataset_title": {"short": "Synthetic Survey"},
                "source_citation": "Synthetic Study",
            },
            dead_variables=["DEAD_Z"],
        )

        calls_seen: list[str] = []

        def _fake_caller(call_name: str, sys_prompt: str, usr_prompt: str) -> str:
            calls_seen.append(call_name)
            if call_name == "dataset_stage_design":
                raise AssertionError("Call 1 MUST be skipped on DatasetMemory cache hit!")
            # Verify cached dead variable and verified facts were injected into Call 2 prompt
            assert "DEAD_Z" in usr_prompt
            raise ds.DatasetStageStop("short-circuit after verifying Call-1 skip", code="test_stop")

        cfg = {
            "v7": {
                "enabled": True,
                "dataset_memory": {"enabled": True, "cache_dir": str(cache_dir)},
            },
            "paths": {"raw_data": str(raw_dir)},
        }
        with pytest.raises(ds.DatasetStageStop) as exc_info:
            ds.run_dataset_stage(
                data_files=[str(data_file)],
                doc_files=[str(doc_file)],
                dataset_name="gen_synth_cache_test",
                question="Does math confidence predict proficiency?",
                stage_dir=tmp_path / "stage_out",
                model_caller=_fake_caller,
                raw_data_dir=raw_dir,
                config=cfg,
            )
        assert exc_info.value.code == "test_stop"
        assert calls_seen == ["dataset_stage_question"]
