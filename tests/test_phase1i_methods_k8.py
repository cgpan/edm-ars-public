"""PHASE1I I10 (K8): the policy-tree helper returns rule_covariates_used.

Two production-path replays:

  * the named round-2 cell (output/p1h_smoke_r2_x1mtheff_itr_r1): the recorded
    analysis_frame + research_spec drive the shipped helpers end to end
    (D1 column resolution -> itr_dr_pseudo_outcomes -> itr_learn_policy_tree);
    the helper must return the covariates the fitted tree actually splits on,
    so generated code never walks tree.tree_ (the recorded crash:
    "truth value ... ambiguous");
  * the recorded crash-replay frame (output/p1h_smoke_r1_x1mtheff_itr_r1's
    _rule_X.npy/_gamma.npy/_rule_cols.json, the artifacts the phase-1h fix
    verification produced): the same shipped helper returns
    [X1SES, X1TXMTSCOR], the pair PHASE1I section 3 names.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "output"
R2_ITR = OUTPUT / "p1h_smoke_r2_x1mtheff_itr_r1"
R1_ITR = OUTPUT / "p1h_smoke_r1_x1mtheff_itr_r1"
TREATMENT = "X1MTHEFF_binary"
OUTCOME = "X4EVRATNDCLG"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_columns(variable: str, columns: list[str]) -> list[str]:
    """D1 resolve_encoded_columns: the direct column, else its encoded group."""
    if variable in columns:
        return [variable]
    encoded = [column for column in columns if column.startswith(variable + "_")]
    if not encoded:
        raise ValueError(f"{variable} is not in the frame")
    return encoded


def _dedup(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in seq:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


@pytest.fixture(scope="module")
def itr_helpers():
    # The production module: the Analyst copies this file into each run's
    # output dir, so this is the helper generated code calls on the next run.
    from src import analysis_helpers

    return analysis_helpers


def test_the_round2_itr_frame_reports_the_covariates_the_tree_used(
    itr_helpers,
) -> None:
    frame = pd.read_csv(R2_ITR / "analysis_frame.csv")
    spec = _read_json(R2_ITR / "research_spec.json")
    columns = list(frame.columns)
    rule_cols = _dedup(
        [
            column
            for variable in spec["rule_covariates"]
            for column in _resolve_columns(variable, columns)
        ]
    )
    adjusted_cols = _dedup(
        [
            column
            for variable in spec["adjustment_set"]
            for column in _resolve_columns(variable, columns)
        ]
    )
    groups = frame["_school_id"].to_numpy()
    gamma = itr_helpers.itr_dr_pseudo_outcomes(
        frame, TREATMENT, OUTCOME, adjusted_cols, groups=groups
    )
    result = itr_helpers.itr_learn_policy_tree(frame, gamma, rule_cols)
    assert isinstance(result, tuple) and len(result) == 4
    tree, rule_text, share, rule_covariates_used = result
    # The helper's own answer must equal the tree's actual split features.
    independent: list[str] = []
    for feature_index in np.asarray(tree.tree_.feature).ravel():
        index = int(feature_index)
        if index >= 0 and rule_cols[index] not in independent:
            independent.append(rule_cols[index])
    assert rule_covariates_used == independent
    # The recorded round-2 frame makes X1SES the only split feature; the
    # helper reports what the tree used, not what it was offered (4 columns).
    assert rule_covariates_used == ["X1SES"]
    assert set(rule_covariates_used) <= set(rule_cols)
    assert len(rule_cols) == 4
    assert isinstance(rule_text, str) and rule_text
    assert 0.02 <= share <= 0.98


def test_the_recorded_crash_replay_returns_ses_and_math_score(itr_helpers) -> None:
    """The recorded replay frame yields exactly the pair section 3 names."""
    for name in ("_rule_X.npy", "_gamma.npy", "_rule_cols.json"):
        if not (R1_ITR / name).exists():
            pytest.skip("the recorded crash-replay artifacts are not in this checkout")
    rule_cols = _read_json(R1_ITR / "_rule_cols.json")
    rule_x = np.load(R1_ITR / "_rule_X.npy")
    gamma = np.load(R1_ITR / "_gamma.npy")
    frame = pd.DataFrame(rule_x, columns=rule_cols)
    tree, _rule_text, share, rule_covariates_used = itr_helpers.itr_learn_policy_tree(
        frame, gamma, rule_cols
    )
    assert rule_covariates_used == ["X1SES", "X1TXMTSCOR"]
    assert share > 0.5
    # The old hand-rolled walk is exactly what crashed; the helper replaces it.
    recorded_preds = np.load(R1_ITR / "_rule_preds.npy")
    assert np.array_equal(tree.predict(frame[rule_cols].to_numpy()), recorded_preds)


def test_a_degenerate_rule_still_raises(itr_helpers) -> None:
    frame = pd.DataFrame({"x": np.linspace(0.0, 1.0, 500)})
    gamma = np.ones(500, dtype=float)  # treat everyone
    with pytest.raises(ValueError, match="degenerate policy rule"):
        itr_helpers.itr_learn_policy_tree(frame, gamma, ["x"])

def test_the_skill_and_the_critic_ask_for_what_the_helper_returns() -> None:
    """K8 acceptance: the ITR skill and the Critic checklist name the 4th value."""
    skill = (
        REPO / "skills" / "methodology" / "causal-itr-policy-learning" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "tree, rule_text, share, rule_covariates_used" in skill
    assert "never walk" in skill
    checklist = (
        REPO / "skills" / "task-type" / "critic-checklist-causal-itr" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "fourth return value" in checklist
    assert "must equal the features the fitted policy tree actually used" in checklist
