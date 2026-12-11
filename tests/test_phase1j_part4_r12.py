"""Round twelve Part 4: what the Writer's prompt renders from the literature context.

The literature context's filter_report (canon_selection, injected_seeds) and
each paper's seed_id name works by bare id that the retrieved pool may not
hold; the Writer cited such works in round 1's ho_pred and round 2's
ho_psy_efficacy and psy_els. The Writer's prompt leaves both out; the run
record and every other agent's prompt keep them.
"""
import copy
import json

from src.agents.writer import Writer

FOUR = ["eccles_wigfield2002", "pajares1996", "lent_brown_hackett1994",
        "betz_hackett1983"]


def _context() -> dict:
    return {
        "search_query": "self-efficacy",
        "papers": [
            {"paperId": "seed_pool2020", "seed_id": "pool2020",
             "title": "Pooled work", "year": 2020},
            {"paperId": "846af4", "title": "Unseeded work", "year": 2019},
        ],
        "filter_report": {
            "canon_selection": [{"id": "eccles_wigfield2002"},
                                {"id": "pajares1996"}],
            "injected_seeds": FOUR,
            "n_kept": 2,
        },
        "novelty_evidence": ["a query"],
    }


def test_filter_report_is_left_out_of_the_writer_view() -> None:
    rendered = Writer._written_literature_context(_context())
    assert "filter_report" not in rendered
    assert rendered["search_query"] == "self-efficacy"
    assert rendered["novelty_evidence"] == ["a query"]


def test_seed_id_is_left_out_of_each_paper() -> None:
    context = _context()
    rendered = Writer._written_literature_context(context)
    assert [paper.get("paperId") for paper in rendered["papers"]] == [
        "seed_pool2020", "846af4"]
    assert all("seed_id" not in paper for paper in rendered["papers"])
    assert [paper.get("title") for paper in rendered["papers"]] == [
        "Pooled work", "Unseeded work"]
    for raw_paper, view_paper in zip(context["papers"], rendered["papers"]):
        assert {key: value for key, value in raw_paper.items()
                if key != "seed_id"} == view_paper


def test_the_input_context_is_not_mutated() -> None:
    context = _context()
    snapshot = copy.deepcopy(context)
    Writer._written_literature_context(context)
    assert context == snapshot


def test_the_rendered_prompt_view_carries_none_of_the_bare_ids() -> None:
    rendered = Writer._written_literature_context(_context())
    text = json.dumps(rendered, sort_keys=True)
    for name in FOUR:
        assert name not in text
