"""Round nine (2026-11-09, N10 Part 3): the ITR specs and the no-split policy
tree's display status.

Owner-approved changes (prompt N10 Part 3, each only after its named check
held): x1mtheff_itr's declared primary key names the ATT the engine computes;
the two M6 policy-learning specs declare the cross-fitted M7 value gain and its
own interval; a policy tree with no split is recorded as not_estimable by the
deterministic ITR contract, so the figure is not placed and the text that says
no tree was learned is true.

No model call, no paid call; synthetic run directories and the locked fixtures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import figure_checks, figure_contract, finalize, itr_contract  # noqa: E402
from src.abstract_fallback import abstract_primary_state  # noqa: E402
from src.release import primary_analysis_status  # noqa: E402

FIX = ROOT / "runs" / "fixtures"
TREE = "itr_fig2_policy_tree"


def _spec(name: str) -> dict:
    return json.loads((FIX / (name + ".json")).read_text(encoding="utf-8"))


def _paper(abstract: str) -> str:
    return (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\begin{abstract}\n"
        + abstract
        + "\n\\end{abstract}\n"
        "\\section{Results}\nThe text.\n"
        "\\end{document}\n"
    )


def _degenerate_results() -> dict:
    return {
        "estimates": {
            "M6": {
                "status": "degenerate",
                "tree_depth": None,
                "policy_rule_text": "treat-all (degenerate rule: share outside [0.02, 0.98])",
            }
        }
    }


# ------------------------------------------------------ the three spec files
def test_x1_declares_the_att_the_engine_computes() -> None:
    spec = _spec("spec_x1mtheff_itr")
    declaration = spec["primary_analysis"]
    assert declaration["method"] == "M1"
    assert declaration["result_keys"] == [
        "estimates.M1.att",
        "estimates.M1.ci_lower",
        "estimates.M1.ci_upper",
    ]
    assert "treated" in declaration["label"].lower()
    results = {"estimates": {"M1": {"att": 0.031, "ci_lower": 0.012, "ci_upper": 0.05}}}
    status = primary_analysis_status(spec, results)
    assert status["failed"] is False
    assert status["missing_keys"] == []
    assert status["error_keys"] == []


def test_the_two_m6_specs_declare_the_cross_fitted_m7_value_with_its_interval() -> None:
    for name in ("spec_ho_itr_apmath_college", "spec_ho2_itr_hsls_apsci"):
        spec = _spec(name)
        # M6 stays the method and the M6-consuming policy-tree figure stays.
        assert spec["primary_method"] == "M6"
        assert TREE in [entry["id"] for entry in spec["required_displays"]]
        declaration = spec["primary_analysis"]
        assert declaration["method"] == "M7"
        assert declaration["result_keys"] == [
            "estimates.M7.value_gain_vs_best_constant",
            "estimates.M7.gain_ci_lower",
            "estimates.M7.gain_ci_upper",
        ]
        assert "cross-fitted" in declaration["label"]
        assert "best constant" in declaration["label"]


def test_the_recorded_ho_itr_m7_gain_is_null_so_its_declared_check_fails_honestly() -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    results = {
        "estimates": {
            "M7": {
                "value_gain_vs_best_constant": None,
                "gain_ci_lower": -0.0034155184912614185,
                "gain_ci_upper": 0.0038072311660241826,
            }
        }
    }
    status = primary_analysis_status(spec, results)
    assert status["failed"] is True
    reported = list(status["missing_keys"]) + list(status["error_keys"])
    assert "estimates.M7.value_gain_vs_best_constant" in reported


# ------------------------------------------------------- the abstract check
def test_an_att_with_its_own_interval_satisfies_the_new_x1_declaration() -> None:
    spec = _spec("spec_x1mtheff_itr")
    state = abstract_primary_state(
        _paper(
            "The adjusted contrast is \\val{estimates.M1.att} (95\\% CI "
            "[\\val{estimates.M1.ci_lower}, \\val{estimates.M1.ci_upper}])."
        ),
        spec,
    )
    assert state["satisfied"] is True
    assert state["interval_required"] is True
    assert state["interval_ok"] is True


def test_the_recorded_ho_itr_abstract_fails_because_its_interval_is_another_quantity() -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    state = abstract_primary_state(
        _paper(
            "The value gain over the best constant policy was "
            "\\val{results.estimates.M6.value_gain_treat_all} with a confidence "
            "interval of [\\val{results.estimates.M7.gain_ci_lower}, "
            "\\val{results.estimates.M7.gain_ci_upper}]."
        ),
        spec,
    )
    assert state["primary_ok"] is True
    assert state["interval_required"] is True
    assert state["interval_ok"] is False
    assert state["satisfied"] is False


# ------------------------------------------- the deterministic status writer
def test_a_degenerate_tree_is_marked_not_estimable_by_the_contract() -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    results = _degenerate_results()
    returned = itr_contract.ensure_itr_display_status(results, spec)
    assert returned is results
    record = results["display_status"][TREE]
    assert record["status"] == "not_estimable"
    assert record["source"] == itr_contract.CONTRACT_DISPLAY_STATUS_SOURCE
    assert "tree_depth" in record["reason"]
    assert itr_contract.contract_not_estimable(results)[TREE] == record["reason"]
    # Idempotent: a second call writes the same record.
    itr_contract.ensure_itr_display_status(results, spec)
    assert results["display_status"][TREE]["reason"] == record["reason"]


def test_a_usable_tree_is_not_marked_not_estimable() -> None:
    spec = _spec("spec_x1mtheff_itr")
    results = {
        "estimates": {
            "M6": {"status": "ok", "tree_depth": 2, "policy_rule_text": "treat if X1SES <= -0.366"}
        }
    }
    itr_contract.ensure_itr_display_status(results, spec)
    assert "display_status" not in results
    assert itr_contract.contract_not_estimable(results) == {}


def test_a_source_less_record_is_not_a_contract_record() -> None:
    results = {
        "estimates": {"M6": {"status": "ok", "tree_depth": 2}},
        "display_status": {
            TREE: {"status": "not_estimable", "reason": "written by an older agent"}
        },
    }
    assert itr_contract.contract_not_estimable(results) == {}


# --------------------------------------------------- the release readers
def _marked_results() -> dict:
    spec = _spec("spec_ho_itr_apmath_college")
    results = _degenerate_results()
    itr_contract.ensure_itr_display_status(results, spec)
    return results


def test_the_release_display_check_does_not_require_a_not_estimable_tree(tmp_path: Path) -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    run = tmp_path / "run"
    output = run / "output"
    output.mkdir(parents=True)
    (output / "results.json").write_text(json.dumps(_marked_results()), encoding="utf-8")
    status = figure_checks.required_display_status(str(run), spec)
    assert TREE not in status["required"]
    assert TREE not in [row["id"] for row in status["missing"]]
    assert [row["id"] for row in status["not_estimable"]] == [TREE]
    assert "tree_depth" in status["not_estimable"][0]["reason"]


def test_a_source_less_record_does_not_excuse_the_display(tmp_path: Path) -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    run = tmp_path / "run"
    output = run / "output"
    output.mkdir(parents=True)
    results = _degenerate_results()
    results["display_status"] = {
        TREE: {"status": "not_estimable", "reason": "written by an older agent"}
    }
    (output / "results.json").write_text(json.dumps(results), encoding="utf-8")
    status = figure_checks.required_display_status(str(run), spec)
    assert TREE in status["required"]
    assert TREE in [row["id"] for row in status["missing"]]


def test_generate_missing_displays_skips_a_marked_tree(tmp_path: Path) -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    results = _marked_results()
    out = tmp_path / "run"
    out.mkdir()
    generated = figure_contract.generate_missing_displays(spec, results, str(out))
    row = {entry["id"]: entry for entry in generated}[TREE]
    assert row["generated"] is False
    assert "recorded not estimable" in row["reason"]
    assert not (out / "fig_itr_fig2_policy_tree.pdf").exists()


def test_assembly_drops_a_marked_display_s_stale_sidecar(tmp_path: Path) -> None:
    spec = _spec("spec_ho_itr_apmath_college")
    results = _marked_results()
    out = tmp_path / "run"
    out.mkdir()
    (out / "fig_itr_fig2_policy_tree.json").write_text(
        json.dumps({"id": TREE, "recorded": True, "values": {"leaf": True}}),
        encoding="utf-8",
    )
    (out / "fig_itr_fig1_policy_values.json").write_text(
        json.dumps({"id": "itr_fig1_policy_values", "recorded": True}),
        encoding="utf-8",
    )
    enriched = finalize._results_with_sidecars(str(out), results)
    sidecar_ids = [entry.get("id") for entry in enriched["figure_sidecars"]]
    assert TREE not in sidecar_ids
    assert "itr_fig1_policy_values" in sidecar_ids
