"""Phase 1i round-2 DIF analysed-n defect (psy_hsls released paper).

Round-2 psy_hsls: the generated Analyst analysis overwrote the psy_dif()
helper's recorded analysed n with the pre-listwise subset size
(dif["n"] = int(len(sub_items))) after the R DIF models had run. For the
X1SESQ5 extreme-quintile facet the recorded n became 7,977 (students with a
non-missing group code) while the fitted models and the helper's groups table
used 5,021 + 2,673 = 7,694 (the excluded middle quintiles are a "nan" group).
The released paper printed two values for one analysed sample: text 7,977,
figure note 7,694. The round-2 page check missed it because it accepts any
recorded facet n.

The fix has two parts, both tested here against the CELL'S OWN recorded
artifacts (read-only; no output/p1i_* write):
* psy_dif(items_df, group, levels=...) applies the level restriction itself,
  so its returned n/groups are the authoritative analysed rows;
* analysis_helpers.ensure_dif_n_consistent(results) promotes the groups-sum
  analysed n into the recorded n at the orchestration seam, keeping the
  discarded value under n_recorded_before.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import analysis_helpers as ah  # noqa: E402
from src import figure_contract  # noqa: E402

PSY_HSLS = ROOT / "output" / "p1i_smoke_r2_psy_hsls_matheff_invariance_r1"
HO_PSY = ROOT / "output" / "p1i_smoke_r2_ho_psy_interest_identity_invariance_r1"
PSY_ELS = ROOT / "output" / "p1i_smoke_r2_psy_els_mathse_calibration_r1"


def _load(cell: Path) -> dict:
    if not (cell / "results.json").is_file():
        pytest.skip("the recorded round-2 cell is absent: " + str(cell))
    return json.loads((cell / "results.json").read_text(encoding="utf-8"))


def _copy(results: dict) -> dict:
    return json.loads(json.dumps(results))


def test_the_round2_psy_hsls_cell_records_the_two_n_it_published() -> None:
    results = _load(PSY_HSLS)
    facet = results["measurement_results"]["P5_dif"]["X1SESQ5"]
    # The defect: recorded n is the pre-listwise subset size, not the analysed n.
    assert facet["n"] == 7977
    assert facet["groups"]["nan"] == 10778
    analysed = ah.dif_analysed_n(facet)
    assert analysed == 5021 + 2673 == 7694
    # The artifact shows the two published values: the paper text prints the
    # recorded n, the figure sidecar/note the analysed n.
    paper = (PSY_HSLS / "paper.tex").read_text(encoding="utf-8")
    assert "P5_dif.X1SESQ5.n" in paper
    sidecar = json.loads((PSY_HSLS / "fig_psy_fig2_dif.json").read_text(encoding="utf-8"))
    # The figure note/sidecar already carries the per-facet analysed ns (the
    # round-1 fix); the sidecar's scalar n is one of the recorded facet ns.
    facet_ns = sidecar.get("facet_ns") or (sidecar.get("encodings_v2") or {}).get("facet_ns") or {}
    assert sorted(int(v) for v in facet_ns.values()) == [7694, 18472]
    assert int(sidecar["n"]) in (7694, 18472)
    note = str(sidecar.get("caption_plain") or sidecar.get("caption") or "")
    assert "7,694" in note and "18,472" in note


def test_ensure_dif_n_consistent_promotes_the_analysed_n() -> None:
    results = _copy(_load(PSY_HSLS))
    fixed = ah.ensure_dif_n_consistent(results)
    facet = fixed["measurement_results"]["P5_dif"]["X1SESQ5"]
    assert facet["n"] == 7694
    assert facet["n_recorded_before"] == 7977
    assert facet["n_source"] == "dif_analysed_groups_sum"
    # The sex facet was already consistent and is untouched.
    sex = fixed["measurement_results"]["P5_dif"]["X1SEX"]
    assert sex["n"] == 18472 and "n_recorded_before" not in sex
    assert fixed["dif_n_corrections"] == [
        {"block": "P5_dif", "facet": "X1SESQ5", "recorded_n": 7977, "analysed_n": 7694}
    ]
    # Idempotent: the orchestration seam may call it twice.
    stable = json.dumps(fixed, sort_keys=True)
    ah.ensure_dif_n_consistent(fixed)
    assert json.dumps(fixed, sort_keys=True) == stable


def test_the_other_released_dif_cells_are_already_consistent() -> None:
    for cell in (HO_PSY, PSY_ELS):
        results = _load(cell)
        before = json.dumps(results, sort_keys=True)
        fixed = ah.ensure_dif_n_consistent(_copy(results))
        assert json.dumps(fixed, sort_keys=True) == before
        assert "dif_n_corrections" not in fixed
    # psy_els records a per-group mapping whose sum is the analysed n; the
    # mapping shape is preserved, never silently scalarised.
    els = _load(PSY_ELS)["measurement_results"]["P5_dif"]["BYSEX"]
    assert isinstance(els["n"], dict)
    assert ah.dif_analysed_n(els) == sum(int(v) for v in els["n"].values()) == 10443


def test_the_figure_fallback_reads_the_corrected_facet_n(tmp_path: Path) -> None:
    results = _copy(_load(PSY_HSLS))
    fixed = ah.ensure_dif_n_consistent(results)
    data_report = json.loads((PSY_HSLS / "data_report.json").read_text(encoding="utf-8"))
    entry = {"id": "psy_fig2_dif", "kind": "figure",
             "title": "DIF Effect Sizes Against Flagging Thresholds"}
    helper, kwargs = figure_contract._fallback_dif(
        entry, fixed, data_report, {}, "psychometrics"
    )
    # The helper receives the recorded block itself and derives per-facet n.
    assert kwargs["dif_record"] is fixed["measurement_results"]["P5_dif"]
    kwargs = dict(kwargs)
    kwargs["out_dir"] = str(tmp_path)
    sidecar = helper(**kwargs)
    facet_ns = (sidecar.get("encodings_v2") or {}).get("facet_ns") or sidecar.get("facet_ns") or {}
    assert sorted(int(v) for v in facet_ns.values()) == [7694, 18472]
    note = str(sidecar.get("caption_plain") or sidecar.get("caption") or "")
    assert "7,694" in note and "18,472" in note


def test_psy_dif_applies_the_level_restriction_itself(monkeypatch) -> None:
    from src import r_bridge

    captured: dict = {}

    def fake_run_r_script(script, payload, timeout_s=0):
        captured["script"] = script
        captured["payload"] = payload
        return {"items": [], "n": 4, "groups": {"A": 2, "B": 2}}

    monkeypatch.setattr(r_bridge, "run_r_script", fake_run_r_script)
    items = pd.DataFrame({"i1": [1, 2, 3, 4], "i2": [4, 3, 2, 1]})
    block = ah.psy_dif(items, ["A", "A", "B", "B", "C", "D"], levels=["A", "B"])
    # The restriction happens BEFORE the R call, so the helper's n/groups
    # describe exactly the rows the DIF models see.
    assert captured["payload"]["group"] == ["A", "A", "B", "B"]
    assert len(captured["payload"]["items"]["i1"]) == 4
    assert block["levels_used"] == ["A", "B"]
    assert block["n"] == 4
    with pytest.raises(ValueError, match="no row matches the requested levels"):
        ah.psy_dif(items, ["A", "B", "C", "D"], levels=["Z"])