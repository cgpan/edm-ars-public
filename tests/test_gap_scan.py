"""The gap-discovery pipeline (brief section 8): plan, collect, rank, draft.

No network here: the transport is injected, so every rule is testable offline.
The load-bearing rule is that the pipeline can NOT produce an approved memo --
"leaves open" is a human judgement, and to_memo refuses without it.
"""
from __future__ import annotations

import pytest

from src.research.scan import (
    ARXIV_CATEGORIES,
    METHODS_JOURNALS,
    Record,
    build_query_plan,
    collect,
    draft_memo,
    rank_neighbours,
)

ATOM = (
    "<feed><entry>"
    "<id>http://arxiv.org/abs/2306.03625v1</id>"
    "<title>Fair Causal Trees for Policy Learning</title>"
    "<summary>Doubly robust fair CATE estimation for iid data.</summary>"
    "<published>2023-06-01T00:00:00Z</published>"
    "</entry></feed>"
)
OPENALEX = (
    '{"results": [{"title": "Multilevel causal inference with cluster weights", '
    '"publication_year": 2021, "doi": "10.1/x"}]}'
)


def _transport(url: str, params: dict) -> tuple[str, int]:
    return (ATOM, 200) if "arxiv" in url else (OPENALEX, 200)


class TestPlan:
    def test_every_named_source_is_covered(self) -> None:
        plan = build_query_plan("multilevel CATE")
        sources = {q.source for q in plan}
        assert sources == {"arxiv", "openalex"}
        assert len([q for q in plan if q.source == "arxiv"]) == len(ARXIV_CATEGORIES)
        assert len([q for q in plan if q.source == "openalex"]) == len(METHODS_JOURNALS)

    def test_the_plan_is_deterministic(self) -> None:
        a = [q.to_dict() for q in build_query_plan("x", years=(2020, 2026))]
        b = [q.to_dict() for q in build_query_plan("x", years=(2020, 2026))]
        assert a == b

    def test_an_empty_topic_is_refused(self) -> None:
        with pytest.raises(ValueError):
            build_query_plan("   ")

    def test_the_year_floor_reaches_the_query(self) -> None:
        plan = build_query_plan("x", years=(2019, 2026))
        openalex = [q for q in plan if q.source == "openalex"][0]
        assert "2019-01-01" in openalex.params["filter"]


class TestCollect:
    def test_records_are_parsed_from_both_sources(self) -> None:
        scan = collect(build_query_plan("x"), _transport)
        titles = {r.title for r in scan.records}
        assert "Fair Causal Trees for Policy Learning" in titles
        assert "Multilevel causal inference with cluster weights" in titles

    def test_a_paper_found_by_many_queries_appears_once(self) -> None:
        scan = collect(build_query_plan("x"), _transport)
        assert len(scan.records) == 2
        assert scan.n_duplicates > 0

    def test_a_failed_query_is_recorded_not_skipped(self) -> None:
        def flaky(url: str, params: dict) -> tuple[str, int]:
            if "arxiv" in url:
                return "", 503
            return OPENALEX, 200

        scan = collect(build_query_plan("x"), flaky)
        assert len(scan.failures) == len(ARXIV_CATEGORIES)
        assert scan.records

    def test_a_source_that_raises_does_not_crash_the_scan(self) -> None:
        def boom(url: str, params: dict) -> tuple[str, int]:
            raise RuntimeError("socket closed")

        with pytest.raises(RuntimeError, match="not evidence that the literature is empty"):
            collect(build_query_plan("x"), boom)

    def test_an_empty_scan_is_an_error_not_a_result(self) -> None:
        with pytest.raises(RuntimeError):
            collect(build_query_plan("x"), lambda u, p: ("<feed></feed>", 200))

    def test_require_any_can_be_disabled_for_a_diagnostic_run(self) -> None:
        scan = collect(build_query_plan("x"), lambda u, p: ("<feed></feed>", 200),
                       require_any=False)
        assert scan.records == []


class TestRank:
    def _records(self) -> list[Record]:
        return [
            Record("arxiv", "Multilevel causal inference", abstract="cluster weights"),
            Record("arxiv", "Byzantine history", abstract="emperors"),
        ]

    def test_relevant_records_rank_first(self) -> None:
        ranked = rank_neighbours("multilevel causal inference", self._records())
        assert ranked[0][1].title == "Multilevel causal inference"

    def test_an_unrelated_record_is_dropped(self) -> None:
        ranked = rank_neighbours("multilevel causal inference", self._records())
        assert all("Byzantine" not in r.title for _, r in ranked)

    def test_top_k_is_respected(self) -> None:
        records = [Record("arxiv", "causal inference " + str(i)) for i in range(20)]
        assert len(rank_neighbours("causal inference", records, top_k=3)) == 3

    def test_an_empty_claim_ranks_nothing(self) -> None:
        assert rank_neighbours("", self._records()) == []


class TestDraft:
    def _draft(self):
        scan = collect(build_query_plan("x"), _transport)
        return draft_memo("fair multilevel CATE", "setting_transfer", scan)

    def test_a_draft_is_not_a_memo(self) -> None:
        draft = self._draft()
        assert draft.neighbours
        with pytest.raises(ValueError, match="leaves open"):
            draft.to_memo(estimand="x")

    def test_a_draft_with_no_neighbours_says_why(self) -> None:
        scan = collect(build_query_plan("x"), lambda u, p: ("<feed></feed>", 200),
                       require_any=False)
        draft = draft_memo("something nobody wrote about", "new_estimand", scan)
        assert draft.complete is False
        assert "assertion" in draft.missing[0]

    def test_a_human_supplied_memo_is_constructible(self) -> None:
        draft = self._draft()
        leaves = {
            r.identifier or r.title: "cluster structure and weighting"
            for _, r in draft.neighbours
        }
        memo = draft.to_memo(
            leaves_open=leaves,
            estimand="individual-weighted multilevel CATE",
            assumptions=["no unmeasured cluster confounding"],
            failure_evidence="existing methods assume iid sampling",
            what_simulation_would_show="coverage holds under 20% ICC",
            what_real_data_would_show="policy value improves",
            success_criteria=["nominal coverage within MCSE"],
            kill_criteria=["bias exceeds 2x MCSE under the null"],
        )
        assert memo.sign_off == "pending"
        assert memo.may_proceed is False
        assert all(n.leaves_open for n in memo.nearest_neighbours)
