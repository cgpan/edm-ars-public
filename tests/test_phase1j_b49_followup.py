"""Batch 49 after its diff review (reviews/n30/fresh_review_b49_diff.md).

1. The OutlineAgent is shown the research spec with the gated by-group display
   left out, by the Writer's rule (the Writer gets the outline in full; round
   109's outline listed the figure in its appendix beside A1).
2. When the gate applies and the folder holds a by-group figure not drawn from
   the run's engine record (one the Analyst drew), it is moved to
   attempts/analyst_figures, as b116 moved such copies, and nothing is drawn in
   its place.
3. A recorded test-split figure that plots fewer rows than the split holds keeps
   the "out of" disclosure (a guard of _repair_recorded_partition_n, which this
   batch leaves as it was: its change for more rows, 49.5, was taken out of the
   batch after the diff review's second look, to be designed on its own).

Every fixture is carried here; nothing reads or writes a recorded output folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

BY_GROUP = "psy_fig_a2_information_by_group"
FINGERPRINT = "f" * 64


def _psy_spec(*, by_group_required: bool = False) -> dict:
    return {
        "task_type": "psychometrics",
        "required_displays": [
            {"id": "psy_fig1_information", "kind": "figure",
             "title": "Test Information and Conditional Standard Error", "required": True,
             "main_text": True, "helper": "psychometric_info_plot", "estimand": "test_information"},
            {"id": "psy_fig_a1_loadings", "kind": "figure",
             "title": "Standardized Loadings With Confidence Intervals", "required": False,
             "main_text": False, "helper": "loadings_dotplot", "estimand": "standardized_loading"},
            {"id": BY_GROUP, "kind": "figure", "title": "Test Information by Group",
             "required": by_group_required, "main_text": by_group_required,
             "helper": "psychometric_info_plot", "estimand": "test_information"},
        ],
    }


def _engine_results() -> dict:
    theta = [-4.0 + 0.2 * index for index in range(41)]
    information = [2.5 * 2.718281828 ** (-0.5 * (value - 0.3) ** 2) + 0.2 for value in theta]
    return {
        "engine": {"status": "ok", "kind": "psychometrics", "fingerprint": FINGERPRINT},
        "measurement_results": {
            "P4_grm": {"theta_grid": theta, "test_information": information, "n": 900, "converged": True},
        },
    }


def _outline_message(spec: dict) -> str:
    from src.agents.outline_agent import OutlineAgent

    return OutlineAgent._build_user_message(OutlineAgent.__new__(OutlineAgent), spec, {}, {}, {})


# --- 1. the OutlineAgent's spec view -------------------------------------------------------


def test_the_outline_agent_is_not_shown_the_gated_figure() -> None:
    spec = _psy_spec()
    original = json.dumps(spec, sort_keys=True)
    message = _outline_message(spec)
    assert BY_GROUP not in message
    assert "Test Information by Group" not in message
    assert "psy_fig_a1_loadings" in message and "psy_fig1_information" in message
    assert json.dumps(spec, sort_keys=True) == original, "the pipeline spec must not be mutated"


def test_the_outline_agent_keeps_what_the_gate_does_not_take() -> None:
    from src import prompt_layout

    # A required entry of that id is not the gated optional one.
    assert BY_GROUP in _outline_message(_psy_spec(by_group_required=True))
    # A spec with nothing to leave out is shown byte for byte as before.
    spec = _psy_spec()
    spec["required_displays"] = spec["required_displays"][:2]
    assert ("## research_spec.json\n" + prompt_layout.json_block(spec)) in _outline_message(spec)


# --- 2. a by-group copy not drawn from the engine record is moved aside ------------------


@pytest.mark.parametrize("copy_fingerprint", [None, "e" * 64])
def test_a_copy_not_drawn_from_this_engine_record_is_moved_aside(tmp_path: Path, copy_fingerprint) -> None:
    from src.figure_contract import display_build_gate, generate_missing_displays

    (tmp_path / (BY_GROUP + ".pdf")).write_bytes(b"%PDF-1.4 drawn elsewhere\n")
    sidecar = {"id": BY_GROUP, "recorded": True, "apa_title": "Test Information by Group"}
    if copy_fingerprint is not None:
        sidecar["engine_fingerprint"] = copy_fingerprint
    (tmp_path / ("fig_" + BY_GROUP + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
    outcomes = {o["id"]: o for o in generate_missing_displays(_psy_spec(), _engine_results(), str(tmp_path))}
    by_group = outcomes[BY_GROUP]
    assert by_group["generated"] is False
    assert by_group["reason"] == (
        display_build_gate({"id": BY_GROUP, "required": False})
        + "; the figure in the folder, not drawn from this run's engine record, was moved to attempts/analyst_figures"
    )
    archive = tmp_path / "attempts" / "analyst_figures"
    assert (archive / (BY_GROUP + ".pdf")).read_bytes() == b"%PDF-1.4 drawn elsewhere\n"
    assert json.loads((archive / ("fig_" + BY_GROUP + ".json")).read_text(encoding="utf-8")) == sidecar
    # Nothing is drawn in its place.
    assert not (tmp_path / (BY_GROUP + ".pdf")).exists()
    assert not (tmp_path / ("fig_" + BY_GROUP + ".json")).exists()


# --- 3. the plotted-rows disclosure for fewer rows, unchanged -------------------------------


def _recorded_sidecar(shape: dict) -> dict:
    caption_plain = shape["title"] + ". " + shape["note"]
    return {
        "id": shape["id"], "recorded": True, "partition": "test", "sample": "held-out test split",
        "n": shape["plotted"], "note": shape["note"], "caption_plain": caption_plain,
        "caption": caption_plain.replace("%", "\\%"),
    }


def test_fewer_plotted_rows_keep_the_out_of_disclosure(tmp_path: Path) -> None:
    """Phase 1i round 1's paired ROC shape (3,463 rows of a 3,477-student split), as before."""
    from src.figure_contract import _repair_recorded_partition_n

    shape = {"id": "pred_fig1_roc_pr", "title": "ROC and Precision-Recall Curves",
             "note": "Model: candidate classifiers; sample: held-out test split (n = 3,463).",
             "plotted": 3463, "split": 3477}
    path = tmp_path / "fig_pred_fig1_roc_pr.json"
    sidecar = _recorded_sidecar(shape)
    path.write_text(json.dumps(sidecar), encoding="utf-8")
    reason = _repair_recorded_partition_n(str(path), sidecar, {}, {"n_test": 3477})
    assert reason.startswith("the recorded figure n was a row-dropped prediction count")
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["n"] == 3477 and written["plotted_n"] == 3463
    assert written["note"] == (
        "Model: candidate classifiers; sample: held-out test split (n = 3,477). The figure is drawn on the "
        "3,463 test students with complete model inputs out of the 3,477-student held-out test split."
    )
