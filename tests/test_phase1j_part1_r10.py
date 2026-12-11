"""Round ten (2026-11-09, N11 Part 1): the no-split display status narrowed
back to its approved scope.

Owner-approved with prompt N11 Part 1: a policy tree is recorded as
not_estimable only on positive evidence that the learned rule has no split -
M6 status "degenerate" (the engine's degeneracy guard) or a recorded
tree_depth of exactly 0. A failed, errored or empty M6 record, a missing/null
tree_depth with any other status, and a mark written in advance on a usable
tree give no reason: the tree stays required, and a figure that is not placed
is missing. contract_not_estimable honours a contract-written record only
while the same results' M6 record still gives that reason.

No model call, no paid call; the locked ITR fixture and synthetic run
directories under tmp_path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import figure_checks, itr_contract  # noqa: E402

FIX = ROOT / "runs" / "fixtures"
TREE = "itr_fig2_policy_tree"


def _spec() -> dict:
    return json.loads((FIX / "spec_ho_itr_apmath_college.json").read_text(encoding="utf-8"))


def _write_run(tmp_path: Path, results: dict) -> str:
    run = tmp_path / "run"
    output = run / "output"
    output.mkdir(parents=True)
    (output / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return str(run)


def _pipeline_results(m6: dict) -> dict:
    """Run the contract seam the pipeline runs, then return the results."""
    results = {"estimates": {"M6": dict(m6)}}
    itr_contract.ensure_itr_contract(results, _spec())
    return results


def _assert_required_and_missing(tmp_path: Path, results: dict) -> None:
    status = figure_checks.required_display_status(_write_run(tmp_path, results), _spec())
    assert TREE in status["required"]
    assert TREE in [row["id"] for row in status["missing"]], status["missing"]
    assert TREE not in [row["id"] for row in status["not_estimable"]]


def test_a_tree_without_a_tree_depth_key_stays_required_and_missing(tmp_path: Path) -> None:
    results = _pipeline_results({"status": "ok", "policy_rule_text": "no depth recorded"})
    assert "display_status" not in results
    assert itr_contract.contract_not_estimable(results) == {}
    _assert_required_and_missing(tmp_path, results)


def test_a_failed_m6_does_not_make_the_tree_not_estimable(tmp_path: Path) -> None:
    results = _pipeline_results({"status": "failed", "tree_depth": None})
    assert "display_status" not in results
    _assert_required_and_missing(tmp_path, results)


def test_an_errored_m6_does_not_make_the_tree_not_estimable(tmp_path: Path) -> None:
    results = _pipeline_results({"status": "error", "tree_depth": None})
    assert "display_status" not in results
    _assert_required_and_missing(tmp_path, results)


def test_an_empty_m6_does_not_make_the_tree_not_estimable(tmp_path: Path) -> None:
    results = _pipeline_results({})
    assert "display_status" not in results
    _assert_required_and_missing(tmp_path, results)


def test_a_mark_written_in_advance_on_a_usable_tree_is_ignored(tmp_path: Path) -> None:
    results = _pipeline_results({"status": "ok", "tree_depth": 2})
    results["display_status"] = {
        TREE: {
            "status": "not_estimable",
            "reason": "written in advance on a usable tree",
            "source": itr_contract.CONTRACT_DISPLAY_STATUS_SOURCE,
        }
    }
    # The stale mark is a contract record by shape, but the M6 record says the
    # tree has a split, so no reader may honour it.
    assert itr_contract.contract_not_estimable(results) == {}
    _assert_required_and_missing(tmp_path, results)


def test_a_degenerate_tree_keeps_the_not_estimable_status(tmp_path: Path) -> None:
    results = _pipeline_results({"status": "degenerate", "tree_depth": None})
    record = results["display_status"][TREE]
    assert record["status"] == "not_estimable"
    assert record["source"] == itr_contract.CONTRACT_DISPLAY_STATUS_SOURCE
    status = figure_checks.required_display_status(_write_run(tmp_path, results), _spec())
    assert TREE not in status["required"]
    assert TREE not in [row["id"] for row in status["missing"]]
    assert [row["id"] for row in status["not_estimable"]] == [TREE]
    assert "degenerate" in status["not_estimable"][0]["reason"]


def test_a_recorded_tree_depth_of_zero_keeps_the_not_estimable_status(tmp_path: Path) -> None:
    results = _pipeline_results({"status": "ok", "tree_depth": 0})
    assert results["display_status"][TREE]["status"] == "not_estimable"
    status = figure_checks.required_display_status(_write_run(tmp_path, results), _spec())
    assert TREE not in status["required"]
    assert TREE not in [row["id"] for row in status["missing"]]
    assert [row["id"] for row in status["not_estimable"]] == [TREE]
