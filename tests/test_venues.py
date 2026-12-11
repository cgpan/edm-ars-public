"""Venue profiles (audit section 7).

Style used to be one config key with no structure, no length target and no
reporting standard attached, and the LSAR venue lived in a different block.
These tests pin the profile contract and the resolution order.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.venues import (
    VenueError,
    available_venues,
    load_venue,
    parse_profile,
    resolve_venue,
    structure_block,
)

VENUES = Path(__file__).parent.parent / "data_registry" / "venues"


class TestShippedProfiles:
    def test_the_four_calibrated_venues_exist(self) -> None:
        assert {"EDM", "AERA_OPEN", "JEDM", "JLA"} <= set(available_venues())

    @pytest.mark.parametrize("name", ["EDM", "AERA_OPEN", "JEDM", "JLA"])
    def test_every_profile_loads_and_is_coherent(self, name: str) -> None:
        profile = load_venue(name)
        assert profile.style in ("conference", "journal")
        assert profile.template.startswith("templates/")
        assert profile.structure, f"{name} has no section plan"
        assert profile.lsar_venue, f"{name} names no LSAR venue"

    def test_edm_is_conference_and_the_journals_are_not(self) -> None:
        assert load_venue("EDM").is_conference is True
        assert load_venue("JEDM").is_conference is False

    def test_the_lsar_venue_matches_the_profile_name(self) -> None:
        for name in available_venues():
            assert load_venue(name).lsar_venue == name

    def test_journal_profiles_use_the_apa_template(self) -> None:
        for name in ("AERA_OPEN", "JEDM", "JLA"):
            assert load_venue(name).template.endswith("paper_template_journal.tex")

    def test_aera_open_declares_the_apa_reporting_standard(self) -> None:
        standard = load_venue("AERA_OPEN").reporting_standard
        assert standard["name"] == "APA_JARS_Quant"
        assert standard["version"]

    def test_every_shipped_profile_parses_as_yaml(self) -> None:
        for path in VENUES.glob("*.yaml"):
            assert yaml.safe_load(path.read_text())

    def test_lookup_is_case_insensitive(self) -> None:
        assert load_venue("aera_open").name == "AERA_OPEN"


class TestValidation:
    def test_unknown_venue_lists_what_exists(self) -> None:
        with pytest.raises(VenueError, match="available"):
            load_venue("NOPE")

    def test_a_missing_style_is_an_error(self) -> None:
        with pytest.raises(VenueError, match="style"):
            parse_profile({"name": "X", "template": "t"})

    def test_an_unknown_style_is_an_error(self) -> None:
        with pytest.raises(VenueError, match="style must be"):
            parse_profile({"name": "X", "style": "poster", "template": "t"})

    def test_a_missing_template_is_an_error(self) -> None:
        with pytest.raises(VenueError, match="template"):
            parse_profile({"name": "X", "style": "journal"})


class TestResolution:
    def test_no_venue_configured_keeps_the_old_behaviour(self) -> None:
        assert resolve_venue({}) is None
        assert resolve_venue({"writer": {}}) is None

    def test_writer_venue_wins(self) -> None:
        profile = resolve_venue({"writer": {"venue": "JEDM"},
                                 "review_gate": {"venue": "EDM"}})
        assert profile is not None and profile.name == "JEDM"

    def test_the_gate_venue_does_not_decide_the_manuscript_style(self) -> None:
        """2026-11-01: this WAS the ACM-output root cause.

        review_gate.venue used to be resolve_venue's fallback, so the shipped
        review_gate.venue: EDM turned every journal run into an ACM one. The
        gate's venue is a review concern; it is answered by resolve_gate_venue.
        """
        assert resolve_venue({"review_gate": {"venue": "EDM"}}) is None

    def test_an_unknown_name_raises_instead_of_degrading_to_conference(self) -> None:
        with pytest.raises(VenueError, match="available"):
            resolve_venue({"writer": {"venue": "NOPE"}})


class TestStructureBlock:
    def test_the_block_lists_every_section(self) -> None:
        block = structure_block(load_venue("AERA_OPEN"))
        for section in load_venue("AERA_OPEN").section_names():
            assert section in block

    def test_the_reporting_standard_is_stated(self) -> None:
        assert "APA_JARS_Quant" in structure_block(load_venue("AERA_OPEN"))

    def test_a_venue_without_a_standard_does_not_claim_one(self) -> None:
        assert "Reporting standard" not in structure_block(load_venue("EDM"))

    def test_no_profile_is_an_empty_block(self) -> None:
        assert structure_block(None) == ""
