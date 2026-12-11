"""Phase 1j WP1: the compact results view and the \\val number list."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from src import numbers as numbers_mod
from src.results_view import OMITTED_PREFIX, compact_results_view, is_long_numeric_array, omitted_paths

ROOT = Path(__file__).resolve().parents[1]
HO_CAU_R1 = ROOT / "output" / "p1i_ho_cau_apmath_college_r1"
HO_PRED_R1 = ROOT / "output" / "p1i_ho_pred_college_application_r1"


def _results() -> dict:
    return {
        "task_id": "demo",
        "estimates": {"M1": {"estimate": 0.12, "se": 0.03}},
        "propensity_scores": {"treated": [0.1 + i / 1000 for i in range(300)], "comparison": [0.2] * 400},
        "roc_curves": {"XGBoost": {"fpr": [i / 100 for i in range(101)], "tpr": [None] + [0.5] * 100}},
        "calibration": {"bins": [0.1, 0.2, 0.3]},
        "labels": ["a"] * 80,
        "sensitivity": {"e_value": 1.8},
    }


def test_long_numeric_arrays_are_replaced_by_a_descriptor_without_numbers() -> None:
    view = compact_results_view(_results())
    for value in (view["propensity_scores"]["treated"], view["propensity_scores"]["comparison"],
                  view["roc_curves"]["XGBoost"]["fpr"], view["roc_curves"]["XGBoost"]["tpr"]):
        assert isinstance(value, str) and value.startswith(OMITTED_PREFIX)
        assert not re.search(r"\d", value), value


def test_everything_else_is_unchanged_and_in_order() -> None:
    results = _results()
    view = compact_results_view(results)
    assert list(view) == list(results)
    assert view["estimates"] == results["estimates"]
    assert view["calibration"] == results["calibration"]
    assert view["labels"] == results["labels"]  # a long list of strings is not a numeric array
    assert view["sensitivity"] == results["sensitivity"]


def test_the_view_never_mutates_the_record() -> None:
    results = _results()
    before = copy.deepcopy(results)
    compact_results_view(results)
    assert results == before


def test_short_and_all_null_lists_are_kept() -> None:
    assert not is_long_numeric_array([0.1] * 49)
    assert is_long_numeric_array([0.1] * 50)
    assert not is_long_numeric_array([None] * 200)
    assert not is_long_numeric_array([0.1] * 60 + ["x"])
    assert not is_long_numeric_array([True] * 60)


def test_omitted_paths_name_the_arrays() -> None:
    assert omitted_paths(_results()) == [
        "propensity_scores.treated",
        "propensity_scores.comparison",
        "roc_curves.XGBoost.fpr",
        "roc_curves.XGBoost.tpr",
    ]


def test_the_writer_critic_and_outline_prompts_carry_the_view() -> None:
    """Every prompt that dumped results.json now dumps the view (source check +
    a direct render of the OutlineAgent message, which needs no agent state)."""
    from src.agents.outline_agent import OutlineAgent

    results = _results()
    marker = "0.299"  # an entry of propensity_scores.treated, nowhere else
    outline = OutlineAgent.__new__(OutlineAgent)
    outline_msg = OutlineAgent._build_user_message(outline, {}, {}, results, {})
    assert OMITTED_PREFIX in outline_msg and marker not in outline_msg
    for module, expected in (
        # Phase 1j WP-T T1: the Writer's two builders now share one
        # run-shared-block head, so the view is serialized there once.
        ("src/agents/writer.py", 1),
        ("src/agents/critic.py", 1),
        ("src/agents/outline_agent.py", 1),
    ):
        text = (ROOT / module).read_text(encoding="utf-8")
        # Phase 1j batch 34: the agents read agent_results_view, which is
        # compact_results_view exactly unless the engine supplied the
        # estimates (src/results_view.py); compact_results_view itself is the
        # falsifier's and is no longer called by an agent.
        assert text.count("agent_results_view(results_object") == expected, module
        assert text.count("compact_results_view(results_object") == 0, module
        assert "json.dumps(results_object or {}, indent=2)" not in text, module
    writer_text = (ROOT / "src/agents/writer.py").read_text(encoding="utf-8")
    assert writer_text.count("_writer_shared_blocks(") == 3  # definition + 2 calls


@pytest.mark.skipif(not (HO_CAU_R1 / "results.json").is_file(), reason="1i batch records not present")
def test_ho_cau_r1_view_drops_only_the_propensity_scores() -> None:
    results = json.loads((HO_CAU_R1 / "results.json").read_text(encoding="utf-8"))
    assert omitted_paths(results) == ["propensity_scores.treated", "propensity_scores.comparison"]
    full = len(json.dumps(results, indent=2))
    compact = len(json.dumps(compact_results_view(results), indent=2))
    assert compact < 0.15 * full


@pytest.mark.skipif(not (HO_CAU_R1 / "results.json").is_file(), reason="1i batch records not present")
def test_raw_arrays_no_longer_crowd_the_number_list() -> None:
    results = json.loads((HO_CAU_R1 / "results.json").read_text(encoding="utf-8"))
    data_report = json.loads((HO_CAU_R1 / "data_report.json").read_text(encoding="utf-8"))
    recorded = (HO_CAU_R1 / "numbers.tex").read_text(encoding="utf-8")
    # The list the 1i Writer was given: 327 of its 601 macros were propensity
    # scores and no E-value or Table 1 number made the cut.
    assert recorded.count("csname num@results.propensity_scores.") == 327  # audit-allow-path (a LaTeX macro name, not an address)
    assert "csname num@results.sensitivity." not in recorded  # audit-allow-path (a LaTeX macro name, not an address)
    # Phase 1j batch 41: the cap now drops the largest lists first, so the
    # old view is measured whole (the recorded file above shows the cap it had).
    old = numbers_mod.inventory(results, data_report, skip_raw_arrays=False, max_macros=10 ** 6)
    new = numbers_mod.inventory(results, data_report)
    old_raw = [e.key for e in old if e.key.startswith("results.propensity_scores.")]
    new_raw = [e.key for e in new if e.key.startswith("results.propensity_scores.")]
    assert len(old_raw) > 250
    assert new_raw == []
    new_keys = {e.key for e in new}
    assert any(key.startswith("results.sensitivity.") for key in new_keys)
    assert any(key.startswith("results.table1_balance.") for key in new_keys)
    assert {e.key for e in old} - new_keys <= {k for k in old_raw}


@pytest.mark.skipif(not (HO_PRED_R1 / "results.json").is_file(), reason="1i batch records not present")
def test_prediction_curves_and_predictions_leave_the_number_list() -> None:
    results = json.loads((HO_PRED_R1 / "results.json").read_text(encoding="utf-8"))
    new = numbers_mod.inventory(results, {})
    # Phase 1j batch 41: the curves' points and the per-row predictions are
    # what leave. The models' scalar AUCs under roc_curves stay in the list
    # (all_models holds the same values); the old cap's alphabetical cut had
    # removed them by their place in the alphabet only.
    assert not [e.key for e in new if e.key.startswith("results.test_predictions.")]
    assert not [
        e.key for e in new
        if e.key.startswith("results.roc_curves.") and any(segment.isdigit() for segment in e.key.split("."))
    ]
