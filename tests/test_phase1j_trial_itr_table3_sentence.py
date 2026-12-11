"""The fix trial (2026-11-11): the texts that name the subgroup table.

The table of a treatment-rule paper prints one policy value for each level
of each subgroup (its caption has said "Subgroup Policy Values" since Phase
1h). Three pipeline texts still called it differences: the phrase of the
sentence the pipeline writes above the table ("Table 3 reports the subgroup
differences in value", in 8 of the 10 recorded 1j treatment-rule papers and
flagged by the falsifier in dev round 95), the display plan's title and
stipend, and the producer registry's phrase. The display data contract had
the same word for the rows until this batch, and the analysis code of round
95 recorded differences.

These tests pin the three texts, that none says "difference", and that the
plan's title is the table's own caption.
"""
from __future__ import annotations

from src import display_text, figure_contract, tables

TABLE = "itr_tab3_subgroups"
ROWS = {
    "X1SEX": {
        "Female": {"policy_value": 0.818, "n": 7188, "n_positive": 5839, "ci_lower": 0.803, "ci_upper": 0.834},
        "Male": {"policy_value": 0.756, "n": 6737, "n_positive": 4962, "ci_lower": 0.740, "ci_upper": 0.772},
    }
}


def plan_entries(node) -> list[dict]:
    found = []
    if isinstance(node, dict):
        if node.get("id") == TABLE:
            found.append(node)
        for value in node.values():
            found.extend(plan_entries(value))
    elif isinstance(node, (list, tuple)):
        for value in node:
            found.extend(plan_entries(value))
    return found


def test_the_sentence_above_the_table_names_what_it_prints():
    display = {"id": TABLE, "kind": "table"}
    assert display_text.citation_phrase(display) == "the estimated policy value in each subgroup"
    assert display_text.display_citation_sentence(display, number=3) == (
        "Table 3 reports the estimated policy value in each subgroup.")
    assert display_text.display_citation_sentence(display, reference="Table~\\ref{tab:itr_tab3_subgroups}") == (
        "Table~\\ref{tab:itr_tab3_subgroups} reports the estimated policy value in each subgroup.")


def test_the_plans_entry_names_policy_values():
    entries = plan_entries(figure_contract.DEFAULT_DISPLAY_PLANS)
    assert entries, "the display plan has no entry for the subgroup table"
    for entry in entries:
        assert entry["title"] == "Subgroup Policy Values"
        assert entry["stipend"] == "Policy value in each subgroup with n and 95% CI."
        assert entry.get("citation", "the estimated policy value in each subgroup") == (
            "the estimated policy value in each subgroup")


def test_no_text_of_the_table_says_difference():
    texts = [display_text.CITATION_BY_DISPLAY_ID[TABLE], figure_contract.DISPLAY_PRODUCER_REGISTRY[TABLE]["citation"]]
    for entry in plan_entries(figure_contract.DEFAULT_DISPLAY_PLANS):
        texts += [str(entry.get(key) or "") for key in ("title", "stipend", "citation")]
    texts.append(figure_contract.analyst_display_contract("itr")["results.estimates.M7.subgroup_value_parity"])
    for text in texts:
        assert "differences" not in text.lower(), text
        assert "value_difference" not in text and "value difference" not in text.lower(), text


def test_the_plans_title_is_the_tables_own_caption():
    results = {"estimates": {"M7": {"policy_value": 0.788, "subgroup_value_parity": ROWS}}}
    table = tables._build_subgroup_values(results, {}, {"X1SEX": "Student's sex"}, "itr")
    title = plan_entries(figure_contract.DEFAULT_DISPLAY_PLANS)[0]["title"]
    assert table["caption"].startswith(title)
    assert table["header"][4] == "Policy value"


def test_the_other_treatment_rule_phrases_are_what_they_were():
    assert display_text.CITATION_BY_DISPLAY_ID["itr_tab1_sample"] == (
        "the analytic sample, the training and evaluation splits, and the outcome rate")
    assert display_text.CITATION_BY_DISPLAY_ID["itr_tab2_policy_values"] == (
        "the estimated college-attendance probability under each assignment rule and the value gain")
