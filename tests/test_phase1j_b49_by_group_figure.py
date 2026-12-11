"""Batch 49 (49.1): the optional "Test Information by Group" figure is not built.

Round 110's psychometric paper printed "Test Information by Group" (p. 40) with
one curve: the analysis records no test information by group (P4_grm holds the
pooled curve only), so the figure repeated the test information figure under a
title that promises groups. The build path now gates that optional display by
its id (figure_contract.display_build_gate), before the recorded-sidecar
short-circuit, and the Writer's display plan and spec view leave it out, so no
sentence cites or counts it (round 109's "Two appendix figures support the
main-text displays." over a one-figure appendix).

Every fixture is carried here; nothing reads or writes a recorded output folder.
"""
from __future__ import annotations

import json
from pathlib import Path

BY_GROUP = "psy_fig_a2_information_by_group"
FINGERPRINT = "f" * 64


def _spec(*, by_group_required: bool = False) -> dict:
    """A psychometric spec shaped like the locked ones (the by-group entry optional)."""
    return {
        "task_type": "psychometrics",
        "required_displays": [
            {"id": "psy_tab3_loadings", "kind": "table", "title": "Standardized Loadings and Reliability",
             "required": True, "main_text": True},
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
    """An ok psychometric engine record with the pooled curve: enough to draw the by-group figure before batch 49."""
    theta = [-4.0 + 0.2 * index for index in range(41)]
    information = [2.5 * 2.718281828 ** (-0.5 * (value - 0.3) ** 2) + 0.2 for value in theta]
    return {
        "engine": {"status": "ok", "kind": "psychometrics", "fingerprint": FINGERPRINT},
        "measurement_results": {
            "P4_grm": {"theta_grid": theta, "test_information": information, "n": 900, "converged": True},
        },
    }


def test_the_gate_names_only_the_optional_by_group_entry() -> None:
    from src.figure_contract import display_build_gate

    reason = display_build_gate({"id": BY_GROUP, "required": False})
    # The record's words hold whether or not the run fitted the graded response model.
    assert reason == (
        "not built: the analysis records no test information by group "
        "(measurement_results.P4_grm records the pooled curve only, when the model is fitted), "
        "so the figure cannot be what its title says"
    )
    # Only an entry marked required: false is gated, and only this id.
    assert display_build_gate({"id": BY_GROUP, "required": True}) is None
    assert display_build_gate({"id": BY_GROUP}) is None
    assert display_build_gate({"id": "psy_fig_a1_loadings", "required": False}) is None
    assert display_build_gate({"id": "psy_fig1_information", "required": False}) is None
    assert display_build_gate("psy_fig_a2_information_by_group") is None


def test_the_builder_refuses_the_optional_by_group_figure() -> None:
    from src.figure_contract import _FallbackUnavailable, _fallback_psychometric_info

    results = _engine_results()
    entry = {"id": BY_GROUP, "title": "Test Information by Group", "required": False}
    try:
        _fallback_psychometric_info(entry, results, {}, {}, "psychometric")
    except _FallbackUnavailable as exc:
        assert "no test information by group" in str(exc)
    else:
        raise AssertionError("the optional by-group figure was built from the pooled curve")
    # A required entry of the same id is built as before (the gate is optional-only).
    _helper, kwargs = _fallback_psychometric_info(dict(entry, required=True), results, {}, {}, "psychometric")
    assert kwargs["mode"] == "information" and len(kwargs["curves"]) == 1


def test_an_ok_engine_record_does_not_build_the_by_group_figure(tmp_path: Path) -> None:
    from src.figure_contract import generate_missing_displays

    outcomes = {o["id"]: o for o in generate_missing_displays(_spec(), _engine_results(), str(tmp_path))}
    by_group = outcomes[BY_GROUP]
    assert by_group["generated"] is False, by_group
    assert "no test information by group" in by_group["reason"], by_group
    assert by_group["required"] is False
    assert not (tmp_path / (BY_GROUP + ".pdf")).exists()
    assert not (tmp_path / ("fig_" + BY_GROUP + ".json")).exists()
    # The gate touches only that id: the pooled figure is drawn from the engine record as before.
    pooled = outcomes["psy_fig1_information"]
    assert pooled["generated"] is True and "engine" in pooled["reason"], pooled
    assert (tmp_path / "psy_fig1_information.pdf").is_file()


def test_the_gate_comes_before_the_recorded_sidecar_short_circuit(tmp_path: Path) -> None:
    """A folder that already holds an engine-drawn by-group figure (as recorded runs do)."""
    from src.figure_contract import generate_missing_displays

    (tmp_path / (BY_GROUP + ".pdf")).write_bytes(b"%PDF-1.4 recorded\n")
    sidecar = {"id": BY_GROUP, "recorded": True, "engine_fingerprint": FINGERPRINT,
               "apa_title": "Test Information by Group"}
    (tmp_path / ("fig_" + BY_GROUP + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
    outcomes = {o["id"]: o for o in generate_missing_displays(_spec(), _engine_results(), str(tmp_path))}
    by_group = outcomes[BY_GROUP]
    assert by_group["generated"] is False
    assert "no test information by group" in by_group["reason"], by_group
    assert "present" not in by_group["reason"]
    # Nothing is drawn, moved or deleted.
    assert (tmp_path / (BY_GROUP + ".pdf")).read_bytes() == b"%PDF-1.4 recorded\n"
    assert json.loads((tmp_path / ("fig_" + BY_GROUP + ".json")).read_text(encoding="utf-8")) == sidecar
    assert not (tmp_path / "attempts").exists()


def test_a_required_by_group_entry_is_built_as_before(tmp_path: Path) -> None:
    from src.figure_contract import generate_missing_displays

    outcomes = {o["id"]: o for o in generate_missing_displays(_spec(by_group_required=True), _engine_results(), str(tmp_path))}
    assert outcomes[BY_GROUP]["generated"] is True, outcomes[BY_GROUP]
    assert (tmp_path / ("fig_" + BY_GROUP + ".json")).is_file()


def test_the_writer_spec_view_leaves_out_the_unbuilt_figure() -> None:
    from src.agents.writer import _writer_research_spec

    spec = _spec()
    original = json.dumps(spec, sort_keys=True)
    view = _writer_research_spec(spec)
    ids = [entry["id"] for entry in view["required_displays"]]
    assert ids == ["psy_tab3_loadings", "psy_fig1_information", "psy_fig_a1_loadings"]
    assert "information by group" not in json.dumps(view).lower()
    assert json.dumps(spec, sort_keys=True) == original, "the pipeline spec must not be mutated"
    # A required entry of that id stays in the view.
    assert BY_GROUP in [entry["id"] for entry in _writer_research_spec(_spec(by_group_required=True))["required_displays"]]


def test_the_writer_display_plan_leaves_out_the_unbuilt_figure() -> None:
    from src.agents.writer import Writer

    block = Writer._display_plan_block(object.__new__(Writer), _spec(), {})
    assert BY_GROUP not in block
    assert "Test Information by Group" not in block
    listed = [line for line in block.splitlines() if line.startswith("- id=")]
    assert len(listed) == 3
    assert "- id=psy_fig_a1_loadings kind=figure (optional appendix)" in block
    assert sum(1 for line in listed if "(optional appendix)" in line) == 1


def test_spec_for_writer_keeps_every_display_without_leave_out() -> None:
    from src.display_text import spec_for_writer

    view = spec_for_writer(_spec())
    assert [entry["id"] for entry in view["required_displays"]] == [
        "psy_tab3_loadings", "psy_fig1_information", "psy_fig_a1_loadings", BY_GROUP,
    ]
