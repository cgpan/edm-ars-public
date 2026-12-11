"""§4 literature relevance and source-quality flags."""
from __future__ import annotations

from src.literature_quality import filter_and_annotate, relevance_score, venue_quality


def _paper(title: str, abstract: str = "", doi: str | None = None, venue: str = "JEDM") -> dict:
    return {
        "title": title,
        "abstract": abstract,
        "doi": doi,
        "venue": venue,
        "year": 2020,
        "paperId": title[:8],
    }


class TestRelevance:
    def test_off_domain_paper_is_dropped(self) -> None:
        spec = {"research_question": "Does school belonging predict high school dropout?"}
        papers = [
            _paper("School belonging and high school dropout", "belonging predicts dropout"),
            _paper("Photonic quantum machine learning", "quantum photonics"),
        ]
        kept, report = filter_and_annotate(
            papers, spec, threshold=0.05, seed_payload={}
        )
        assert len(kept) == 1
        assert report["n_dropped"] == 1

    def test_seeded_title_is_kept_even_at_low_overlap(self) -> None:
        spec = {"research_question": "dropout prediction"}
        papers = [_paper("A classic study of school completion", "completion")]
        kept, _ = filter_and_annotate(
            papers, spec, threshold=0.9, seeds=["school completion"], seed_payload={}
        )
        assert len(kept) == 1 and kept[0]["seeded"]

    def test_score_is_bounded(self) -> None:
        question = {"dropout", "school"}
        assert 0 <= relevance_score(_paper("dropout school"), question) <= 1


class TestSourceQuality:
    def test_missing_doi_is_flagged(self) -> None:
        quality = venue_quality(_paper("A paper", doi=None))
        assert "no_doi" in quality["flags"]

    def test_a_doi_and_venue_pass(self) -> None:
        quality = venue_quality(_paper("A paper", doi="10.1/x"))
        assert quality["flags"] == []
