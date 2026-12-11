"""JSON codebooks from the owner's new datasets ingest as Tier-2 drafts (7).

Four supplied datasets ship their variable documentation as an R-style JSON dump
rather than a printed codebook. A JSON entry has no page, so provenance is the
JSON pointer instead -- checkable in a way "somewhere in the manual" is not.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.onboarding import (
    DOCUMENTED,
    TIER_DRAFT,
    build_draft,
    detect_codebook_format,
    parse_json_codebook,
)

DUMP = {
    "object": "demo",
    "rows": 100,
    "columns": 3,
    "variables": [
        {"name": "lea", "storage_class": "factor", "factor_levels": ["1", "2"]},
        {"name": "score", "storage_class": "numeric"},
        {"name": "sex", "storage_class": "factor", "factor_levels": ["F", "M"]},
    ],
}

FRAME = pd.DataFrame(
    {"lea": ["1", "2", "1"], "score": [1.5, 2.5, 3.5], "sex": ["F", "M", "F"]}
)


class TestParsing:
    def test_json_is_detected(self) -> None:
        assert detect_codebook_format(json.dumps(DUMP)) == "json"

    def test_a_printed_codebook_is_still_text(self) -> None:
        assert detect_codebook_format("X1SEX     Student sex\n  1 = Male\n") == "text"

    def test_every_variable_becomes_an_entry(self) -> None:
        entries = parse_json_codebook(json.dumps(DUMP))
        assert [entry.code for entry in entries] == ["lea", "score", "sex"]

    def test_each_entry_carries_a_pointer(self) -> None:
        entries = parse_json_codebook(json.dumps(DUMP))
        assert [entry.pointer for entry in entries] == [
            "variables[0]",
            "variables[1]",
            "variables[2]",
        ]

    def test_a_malformed_dump_yields_nothing(self) -> None:
        assert parse_json_codebook("{not json") == []
        assert parse_json_codebook('{"rows": 3}') == []


class TestDraft:
    def test_build_draft_dispatches_on_the_format(self) -> None:
        draft = build_draft(json.dumps(DUMP), FRAME, dataset_name="demo")
        assert len(draft["fields"]) == 3

    def test_the_draft_is_tier_two_and_ready(self) -> None:
        draft = build_draft(json.dumps(DUMP), FRAME, dataset_name="demo")
        assert draft["tier"] == TIER_DRAFT
        assert draft["validation"]["ready_for_review"] is True

    def test_provenance_points_at_the_json_variable(self) -> None:
        draft = build_draft(json.dumps(DUMP), FRAME, dataset_name="demo")
        for index, field in enumerate(draft["fields"]):
            assert field["provenance"]["pointer"] == f"variables[{index}]"

    def test_a_documented_field_is_marked_documented(self) -> None:
        draft = build_draft(json.dumps(DUMP), FRAME, dataset_name="demo")
        assert draft["fields"][0]["confidence"] == DOCUMENTED

    def test_a_variable_absent_from_the_data_blocks_review(self) -> None:
        draft = build_draft(
            json.dumps(DUMP), FRAME.drop(columns=["score"]), dataset_name="demo"
        )
        assert "score" in draft["validation"]["absent_from_data"]
        assert draft["validation"]["ready_for_review"] is False


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/CHEM97_1997/documentation/Chem97_variables.json",
        "data/raw/Project_STAR/documentation/star_variables.json",
    ],
)
def test_the_real_supplied_dumps_parse(path: str) -> None:
    file = Path(__file__).parent.parent / path
    if not file.exists():
        pytest.skip("dataset not present in this workspace")
    entries = parse_json_codebook(file.read_text(encoding="utf-8"))
    assert entries, path
    assert all(entry.pointer.startswith("variables[") for entry in entries)


class TestStorageClass:
    def test_a_documented_factor_is_typed_categorical(self) -> None:
        entries = parse_json_codebook(json.dumps(DUMP))
        assert entries[0].storage == "factor"

    def test_a_numeric_factor_is_not_contradicted(self) -> None:
        # R factors arrive as integers in a CSV; that is storage, not a defect.
        # The frame needs more than ten distinct values, or pandas' cardinality
        # rule already calls the column categorical and the note is moot.
        frame = pd.DataFrame(
            {
                "lea": list(range(20)),
                "score": [float(i) for i in range(20)],
                "sex": ["F", "M"] * 10,
            }
        )
        draft = build_draft(json.dumps(DUMP), frame, dataset_name="demo")
        lea = next(f for f in draft["fields"] if f["name"] == "lea")
        assert lea["type"] == "categorical"
        assert lea["confidence"] == DOCUMENTED
        assert any("stored numerally" in note for note in lea["notes"])

    def test_a_documented_factor_absent_from_the_data_still_blocks(self) -> None:
        draft = build_draft(
            json.dumps(DUMP), FRAME.drop(columns=["lea"]), dataset_name="demo"
        )
        assert "lea" in draft["validation"]["absent_from_data"]

