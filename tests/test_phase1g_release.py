"""Phase 1g section 2.1/2.2 release-path invariants.

The battery runs once, on the released files.  It may not be followed by a step
that edits paper.tex, and it may not restore a stored result.  The archived
Phase 1f cells are the falsifier: running the recomputation on them surfaces
exactly the cells whose stored facts were not the released files' facts.
"""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from src import finalize as finalize_module  # noqa: E402
from src.released_facts import (  # noqa: E402
    RECOMPUTABLE_FACTS,
    compare_facts,
    missing_required_displays,
    recompute_fail_closed,
)


def _fixture_tex(required_label: str = "fig:keep") -> str:
    return (
        "\\documentclass{article}\n\\begin{document}\n"
        "\\section{Results}\n" + ("We report results. " * 200)
        + "\n\\begin{figure}\\caption{Kept}\\label{" + required_label + "}\\end{figure}\n"
        "\\end{document}\n"
    )


def _fixture_spec() -> dict:
    return {
        "required_displays": [
            {"id": "keep", "kind": "figure", "required": True, "main_text": True,
             "title": "Kept"},
            {"id": "gone", "kind": "figure", "required": True, "main_text": True,
             "title": "Gone"},
        ]
    }


class TestBatteryOrdering:
    def test_the_battery_is_after_the_final_compile_and_pdf_read(self) -> None:
        source = inspect.getsource(finalize_module.finalize_manuscript)
        battery = source.index("FINAL RELEASE BATTERY")
        compile_call = source.index("_compile_release(output_dir, config, log)")
        pdf_integrity = source.index("_pdf_integrity(output_dir, log)")
        assert compile_call < pdf_integrity < battery, (
            "the release battery must read the files the reader gets: compile "
            "and the PDF read come first"
        )

    def test_no_stored_check_result_is_restored(self) -> None:
        source = inspect.getsource(finalize_module.finalize_manuscript)
        # The I2 rollback shape: a snapshot restored over the final result.
        assert "checks_pre_consistency" not in source
        assert "flags_pre_consistency" not in source
        assert "result[\"checks\"] = checks_pre_consistency" not in source

    def test_the_released_fact_check_is_on_by_default_and_blocks(self) -> None:
        # Phase 1h section 3 (J20/J21) supersedes the 1g "off unless a config
        # opts in" default: the release-time recompute IS the release
        # decision's evidence, its disagreement is its own blocking fact
        # (fact_recompute_mismatch), and a config can only opt out explicitly.
        source = inspect.getsource(finalize_module.finalize_manuscript)
        assert 'get("released_fact_check", True)' in source
        assert "fact_recompute_mismatch" in source


class TestRecomputation:
    def test_missing_required_display_is_detected_from_the_source(self) -> None:
        tex = _fixture_tex("fig:keep")
        assert missing_required_displays(_fixture_spec(), tex) == ["gone"]

    def test_compare_facts_names_a_stored_fact_the_files_refute(self, tmp_path: Path) -> None:
        (tmp_path / "paper.tex").write_text(_fixture_tex("fig:keep"), encoding="utf-8")
        (tmp_path / "research_spec.json").write_text(
            json.dumps(_fixture_spec()), encoding="utf-8"
        )
        (tmp_path / "results.json").write_text("{}", encoding="utf-8")
        (tmp_path / "data_report.json").write_text("{}", encoding="utf-8")
        record = compare_facts(
            str(tmp_path),
            {"required_display_missing": False},
            config={},
        )
        facts = [item["fact"] for item in record["mismatches"]]
        assert "required_display_missing" in facts
        assert record["mismatches"][0]["recomputed"] is True


#: The historical defects the recomputation must surface on the archived 1f
#: cells.  Three classes, all section 2.1 violations:
#:   required_display_missing - the I2 rollback restored a pre-assembler fact
#:   code_identifier_in_prose / figure_caption_mismatch - the compile repair
#:     edited paper.tex AFTER the battery, so the stored fact is not the tex's
#:   assistant_text / figure_caption_mismatch - the PDF-page checks ran on the
#:     pre-finalize render, not on the released PDF
#:
#: Phase 1h: the two x4college cells that used to appear here
#: (p1f_rev0_x1mtheff_x4college_r3 and p1f_rev2_x1mtheff_x4college_r1) were a
#: figure_caption_mismatch CHECKER false positive, not a stored-fact defect.
#: The 1g sentence splitter's str.replace("p.", ...) corrupted the "Group."
#: sentence boundary and glued "Table 1 reports baseline Characteristics..."
#: to "Figure 1 shows standardized mean differences..."; the old
#: DEFAULT_MODEL_NAMES matcher then read "Baseline" as Figure 1's model.  The
#: independent label auditor labelled the hits false (2/2 sampled), and the
#: cause is fixed in 3a37385 (manuscript_checks._ABBREVIATION_RE look-behind;
#: "Baseline" is not a model family).  The archived finalize.json records
#: figure_caption_mismatch = false, which is what the released files show.
#: They are kept as asserted agreement cells below, so the fix cannot silently
#: regress into a mismatch.
I2_AND_ORDERING_MISMATCHES = {
    "p1f_rev0_paired_prediction_dropout_r1": ["required_display_missing"],
    "p1f_rev0_paired_prediction_dropout_r2": ["required_display_missing"],
    "p1f_rev0_paired_prediction_dropout_r3": ["required_display_missing"],
    "p1f_rev0_x1mtheff_itr_r1": ["code_identifier_in_prose"],
    "p1f_rev0_x1mtheff_itr_r2": ["code_identifier_in_prose"],
    "p1f_rev0_x1mtheff_itr_r3": ["code_identifier_in_prose"],
    "p1f_rev0_x1mtheff_x4college_r2": ["code_identifier_in_prose"],
    "p1f_rev2_ho_pred_college_application_r2": ["required_display_missing"],
    "p1f_rev2_paired_prediction_dropout_r3": ["required_display_missing"],
    "p1f_rev2_x1mtheff_itr_r2": ["code_identifier_in_prose"],
    "p1f_rev2_x1mtheff_x4college_r3": ["code_identifier_in_prose"],
}

#: The three I2 rollback cells (the owner named them); the recomputation MUST
#: fail on all three.
I2_ROLLBACK_CELLS = (
    "p1f_rev0_paired_prediction_dropout_r1",
    "p1f_rev2_paired_prediction_dropout_r3",
    "p1f_rev2_ho_pred_college_application_r2",
)

#: Phase 1h: cells whose 1g mismatch was a CHECKER false positive, not a stored
#: fact the released files refute.  The fixed producer agrees with the stored
#: fact, so these are asserted agreement cells -- their absence from
#: I2_AND_ORDERING_MISMATCHES is a checked fact, never a silent skip.
CHECKER_FALSE_POSITIVES_FIXED = {
    "p1f_rev0_x1mtheff_x4college_r3": "figure_caption_mismatch",
    "p1f_rev2_x1mtheff_x4college_r1": "figure_caption_mismatch",
}


def _archived_output_root() -> Path:
    root = Path(os.environ.get("EDM_ARS_OUTPUT_ROOT", ROOT / "output"))
    return root


@pytest.mark.skipif(
    not (_archived_output_root() / "p1f_rev0_paired_prediction_dropout_r1").exists(),
    reason="archived 1f cells are not in this checkout (run with EDM_ARS_OUTPUT_ROOT)",
)
class TestArchivedCells:
    def test_the_1f_invariant_surfaces_exactly_the_stored_fact_defects(self) -> None:
        from src.released_facts import compare_with_stored

        root = _archived_output_root()
        found = {}
        for name, expected in I2_AND_ORDERING_MISMATCHES.items():
            run_dir = root / name
            assert run_dir.exists(), (
                "archived cell missing from this checkout: " + str(run_dir)
                + " (the archived 1f evidence is part of the gate; a missing cell fails)"
            )
            record = compare_with_stored(str(run_dir), config={})
            facts = sorted(item["fact"] for item in record["mismatches"])
            if facts:
                found[name] = facts
        assert found == I2_AND_ORDERING_MISMATCHES, (
            "the archived 1f cells are the falsifier for section 2.1: the "
            "recomputation must keep naming the same stored-fact defects"
        )

    def test_the_labelled_caption_mismatch_false_positives_are_agreements_now(self) -> None:
        from src.released_facts import compare_with_stored, recompute_fail_closed

        root = _archived_output_root()
        for name, fact in CHECKER_FALSE_POSITIVES_FIXED.items():
            run_dir = root / name
            assert run_dir.exists(), (
                "archived cell missing from this checkout: " + str(run_dir)
                + " (the archived 1f evidence is part of the gate; a missing cell fails)"
            )
            stored = json.loads((run_dir / "finalize.json").read_text(encoding="utf-8"))
            stored_fact = bool((stored.get("fail_closed") or {}).get(fact))
            recomputed_fact = recompute_fail_closed(str(run_dir), config={}).get(fact)
            # The released files and the stored fact agree; the old mismatch was
            # the producer's false positive, never a stored-fact defect.
            assert stored_fact is False, name
            assert recomputed_fact is False, name
            mismatch_facts = [
                item["fact"]
                for item in compare_with_stored(str(run_dir), config={})["mismatches"]
            ]
            assert fact not in mismatch_facts, name

    def test_the_three_i2_rollback_cells_fail_the_invariant(self) -> None:
        from src.released_facts import compare_with_stored

        root = _archived_output_root()
        for name in I2_ROLLBACK_CELLS:
            record = compare_with_stored(str(root / name), config={})
            facts = [item["fact"] for item in record["mismatches"]]
            assert "required_display_missing" in facts, name
