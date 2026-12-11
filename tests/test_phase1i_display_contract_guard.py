"""Phase 1i round-2: display-contract path guard.

The round-2 release suite caught a display-contract placeholder leaking into a
release fact: psy_tab2_fit's "requires" was the phase-1f non-path string
"measurement_results.<fit blocks>". It never resolved, so its availability
record was always available=False; the round-2 reason field (truthfully) named
it absent, and figure_checks.required_display_status counts an unavailable
display with a reason as missing. On the frozen round-1 psy_hsls cell the
stored fact was False but the recompute flipped to True ->
fact_recompute_mismatch.

Fix (display owner): psy_tab2_fit requires ["measurement_results.*.fit"], the
wildcard the tables._build_fit producer actually scans. This test keeps any
"<...>" placeholder out of the registry and pins the frozen-cell recompute.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import figure_checks, figure_contract, released_facts

ROOT = Path(__file__).resolve().parents[1]
PSY_HSL = ROOT / "output" / "p1h_smoke_r1_psy_hsls_matheff_invariance_r1"


class TestNoPlaceholderRequirements:
    def test_no_registry_requires_entry_is_a_placeholder(self) -> None:
        offenders: list[str] = []
        for display_id, entry in figure_contract.DISPLAY_PRODUCER_REGISTRY.items():
            for path in entry.get("requires") or []:
                text = str(path)
                if "<" in text or ">" in text:
                    offenders.append(display_id + ": " + text)
        assert offenders == [], (
            "display contract requires must be resolvable paths, not prose "
            "placeholders: " + repr(offenders)
        )

    def test_every_requires_path_is_a_dotted_contract_path(self) -> None:
        for display_id, entry in figure_contract.DISPLAY_PRODUCER_REGISTRY.items():
            for path in entry.get("requires") or []:
                alternative = str(path).split("|")[0]
                assert alternative.startswith(
                    ("results.", "data_report.", "measurement_results.")
                ), (display_id, alternative)

    def test_the_fit_table_requires_the_wildcard_the_builder_scans(self) -> None:
        entry = figure_contract.DISPLAY_PRODUCER_REGISTRY["psy_tab2_fit"]
        assert entry["requires"] == ["measurement_results.*.fit"]


class TestFrozenCellRecomputeStaysClean:
    def test_the_frozen_round1_psy_hsls_cell_recomputes_required_display_false(
        self,
    ) -> None:
        if not PSY_HSL.is_dir():
            pytest.skip("the round-1 recorded cell is not in this checkout")
        spec = json.loads((PSY_HSL / "research_spec.json").read_text(encoding="utf-8"))
        status = figure_checks.required_display_status(str(PSY_HSL), spec)
        assert status["missing"] == [], status["missing"]
        assert "psy_tab2_fit" in status["present"]
        flags = released_facts.recompute_fail_closed(str(PSY_HSL), spec=spec)
        assert flags.get("required_display_missing") is False

    def test_the_recorded_fit_table_availability_is_available(self) -> None:
        if not PSY_HSL.is_dir():
            pytest.skip("the round-1 recorded cell is not in this checkout")
        spec = json.loads((PSY_HSL / "research_spec.json").read_text(encoding="utf-8"))
        status = figure_checks.required_display_status(str(PSY_HSL), spec)
        fit = status["availability"]["psy_tab2_fit"]
        assert fit["available"] is True
        assert fit["missing"] == []
        assert fit["reason"] == ""
