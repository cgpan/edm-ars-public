"""Registry drafts carry provenance and confidence, and are checked against data.

Brief section 7: for a new dataset the registry draft must give every field a
provenance (document and page) and a confidence, be validated against the
actual data, and require the owner's review before it becomes Tier 1.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.onboarding import (
    CONTRADICTED,
    DOCUMENTED,
    TIER_DRAFT,
    build_draft,
    parse_codebook,
    validate_against_data,
    propose_fields,
)

CODEBOOK = """
Page 1
X1TXMTSC  Mathematics standardized score, base year
  -8 = Missing
X1SEX     Student sex
  1 = Male
Page 2
X1MOTHED  Mother's education level
  -9 = Not ascertained
"""

FRAME = pd.DataFrame(
    {
        "X1TXMTSC": [55.1, 60.2, 49.3],
        "X1SEX": [1, 2, 1],
        "X1MOTHED": [3.0, 4.0, 2.0],
    }
)


class TestParsing:
    def test_fields_and_pages(self) -> None:
        entries, _ = parse_codebook(CODEBOOK)
        by_code = {e.code: e for e in entries}
        assert set(by_code) == {"X1TXMTSC", "X1SEX", "X1MOTHED"}
        assert by_code["X1SEX"].page == 1
        assert by_code["X1MOTHED"].page == 2

    def test_missing_codes_are_attributed_to_their_variable(self) -> None:
        _, missing = parse_codebook(CODEBOOK)
        pairs = {(m.variable, m.code) for m in missing}
        assert ("X1TXMTSC", "-8") in pairs
        assert ("X1MOTHED", "-9") in pairs

    def test_an_empty_codebook_yields_nothing(self) -> None:
        assert parse_codebook("") == ([], [])


class TestDraft:
    def test_every_field_carries_its_provenance(self) -> None:
        draft = build_draft(CODEBOOK, FRAME, dataset_name="demo")
        for field in draft["fields"]:
            assert field["provenance"]["source"] == "codebook"
            assert field["provenance"]["page"] >= 1
            assert field["provenance"]["quote"]

    def test_a_clean_draft_is_ready_for_review_but_still_tier_2(self) -> None:
        # "Clean" means every documented missing code actually occurs, which
        # the default fixture deliberately does not satisfy.
        frame = FRAME.copy()
        frame.loc[0, "X1TXMTSC"] = -8.0
        frame.loc[0, "X1MOTHED"] = -9.0
        draft = build_draft(CODEBOOK, frame, dataset_name="demo")
        assert draft["validation"]["contradicted"] == []
        assert draft["validation"]["ready_for_review"] is True
        assert draft["tier"] == TIER_DRAFT
        assert "human review" in draft["tier_note"].lower()

    def test_a_variable_missing_from_the_data_blocks_review(self) -> None:
        frame = FRAME.drop(columns=["X1MOTHED"])
        draft = build_draft(CODEBOOK, frame, dataset_name="demo")
        assert "X1MOTHED" in draft["validation"]["absent_from_data"]
        assert draft["validation"]["ready_for_review"] is False


class TestValidation:
    def test_a_documented_field_that_agrees_is_documented(self) -> None:
        entries, missing = parse_codebook(CODEBOOK)
        drafts = propose_fields(entries, missing)
        validate_against_data(drafts, FRAME)
        by_name = {d.name: d for d in drafts}
        assert by_name["X1SEX"].confidence == DOCUMENTED

    def test_a_documented_missing_code_absent_from_the_data_contradicts(self) -> None:
        # -8 is documented for X1TXMTSC but does not occur in this frame.
        entries, missing = parse_codebook(CODEBOOK)
        drafts = propose_fields(entries, missing)
        validate_against_data(drafts, FRAME)
        by_name = {d.name: d for d in drafts}
        assert by_name["X1TXMTSC"].confidence == CONTRADICTED
        assert any("never occur" in note for note in by_name["X1TXMTSC"].notes)

    def test_a_missing_code_that_does_occur_is_not_a_contradiction(self) -> None:
        frame = FRAME.copy()
        frame.loc[0, "X1TXMTSC"] = -8.0
        entries, missing = parse_codebook(CODEBOOK)
        drafts = propose_fields(entries, missing)
        validate_against_data(drafts, frame)
        by_name = {d.name: d for d in drafts}
        assert by_name["X1TXMTSC"].confidence == DOCUMENTED

    def test_the_type_is_filled_in_from_the_data(self) -> None:
        entries, missing = parse_codebook(CODEBOOK)
        drafts = propose_fields(entries, missing)
        assert all(d.type == "unknown" for d in drafts)
        validate_against_data(drafts, FRAME)
        assert all(d.type != "unknown" for d in drafts)


class TestNoSelfPromotion:
    def test_the_draft_cannot_claim_tier_one(self) -> None:
        draft = build_draft(CODEBOOK, FRAME, dataset_name="demo")
        assert draft["tier"] == 2
        assert draft["tier"] != 1
