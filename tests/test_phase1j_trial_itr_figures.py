"""The fix trial (2026-11-11): a treatment-rule figure must be a figure of the record.

Round 93's x1mtheff_itr paper printed, in its text and tables, the rule and the
policy values of results.json (a split on the mathematics score at 30.23;
.777, .779, .748). Its two figures were drawn by the Analyst's own plot call
from another fit: a rule that splits on socioeconomic status at -0.37, values
of .79, .79 and .76, the value gain's interval beside the learned rule's
point, and a note that named the held-out test split with 14,042 rows where
that split holds 2,941. The falsifier read four error-level findings off the
two figures. The display step kept them because a sidecar and a PDF existed.

generate_missing_displays now compares a recorded treatment-rule figure with
the record and rebuilds it from the record when they disagree, keeping a copy
of the Analyst's version. What these tests hold:

- a figure of the record is left alone, byte for byte;
- each kind of disagreement alone is rebuilt: another value, an interval that
  does not hold its own point, more rows than the test split it names, other
  splits;
- wording is not a disagreement, nor is a digit beyond what is printed;
- a rule text that cannot be parsed, or a record without values, gives no
  verdict and no rebuild;
- the rebuilt figure holds the record's values and sample, the Analyst's
  version is kept, and a second pass changes nothing.

Each test builds a small run folder in a scratch directory with the host's own
figure builders, so nothing is read from or written to a recorded output/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import figure_contract as fc  # noqa: E402

VALUES_ID, RULE_ID = "itr_fig1_policy_values", "itr_fig2_policy_tree"
LABELS = {"X1TXMTSCOR": "Mathematics score", "X1SES": "Socioeconomic status"}
RULE_TEXT = (
    "|--- X1TXMTSCOR <= 30.23\n|   |--- class: 1\n|--- X1TXMTSCOR >  30.23\n"
    "|   |--- X1SES <= 0.47\n|   |   |--- class: 1\n|   |--- X1SES >  0.47\n|   |   |--- class: 0\n"
)
#: The Analyst's other rule, as round 93's figure drew it.
OTHER_RULE = {
    "feature": "Socioeconomic status", "threshold": -0.37,
    "left": {"feature": "Mathematics score", "threshold": 61.22,
             "left": {"action": "Prioritize", "leaf": True},
             "right": {"action": "Do not prioritize", "leaf": True}},
    "right": {"feature": "Socioeconomic status", "threshold": -0.3,
              "left": {"action": "Do not prioritize", "leaf": True},
              "right": {"action": "Prioritize", "leaf": True}},
}


def _results() -> dict:
    return {"estimates": {
        "M6": {"policy_rule_text": RULE_TEXT, "rule_covariates_used": ["X1TXMTSCOR", "X1SES"],
               "tree_depth": 2},
        "M7": {"policy_value": 0.777232, "value_treat_all": 0.779085, "value_treat_none": 0.748386,
               "value_gain_vs_best_constant": -0.001852, "gain_ci_lower": -0.005140,
               "gain_ci_upper": 0.001291, "n": 15518},
    }}


@pytest.fixture()
def run(tmp_path: Path, monkeypatch) -> Path:
    """A run folder whose two figures the host drew from the record."""
    monkeypatch.setattr(fc, "_registry_labels", lambda output_dir, data_report: dict(LABELS))
    task = next(key for key, family in fc._FAMILY_BY_TASK_TYPE.items() if family == "itr")
    (tmp_path / "research_spec.json").write_text(json.dumps({"task_type": task}))
    (tmp_path / "data_report.json").write_text(json.dumps(
        {"analytic_n": 15518, "n_train": 12577, "n_test": 2941, "original_n": 23503}
    ))
    (tmp_path / "results.json").write_text(json.dumps(_results()))
    outcomes = _display_step(tmp_path)
    assert outcomes[VALUES_ID]["generated"] is True and outcomes[RULE_ID]["generated"] is True
    return tmp_path


def _display_step(folder: Path, results: dict | None = None) -> dict:
    spec = json.loads((folder / "research_spec.json").read_text())
    results = _results() if results is None else results
    return {item["id"]: item for item in fc.generate_missing_displays(spec, results, str(folder))}


def _sidecar(folder: Path, figure_id: str) -> dict:
    return json.loads((folder / ("fig_" + figure_id + ".json")).read_text())


def _write_sidecar(folder: Path, figure_id: str, record: dict) -> None:
    (folder / ("fig_" + figure_id + ".json")).write_text(json.dumps(record, indent=2))


def _estimates(folder: Path) -> dict:
    return {row["label"]: row.get("estimate", row.get("value"))
            for row in _sidecar(folder, VALUES_ID)["values"]}


def _kept(folder: Path) -> list[str]:
    archive = folder / fc.ENGINE_FIGURE_ARCHIVE
    return sorted(path.name for path in archive.glob("*")) if archive.is_dir() else []


# --- a figure of the record is left alone ------------------------------------------------

def test_a_figure_drawn_from_the_record_is_left_alone(run: Path) -> None:
    before = {name: (run / name).read_bytes() for name in (
        "fig_" + VALUES_ID + ".json", "fig_" + RULE_ID + ".json",
        VALUES_ID + ".pdf", RULE_ID + ".pdf",
    )}
    outcomes = _display_step(run)
    for figure_id in (VALUES_ID, RULE_ID):
        assert outcomes[figure_id]["generated"] is False
        assert outcomes[figure_id]["reason"] == "present (recorded sidecar and PDF exist)"
    assert {name: (run / name).read_bytes() for name in before} == before
    assert _kept(run) == []
    assert _estimates(run)["Learned rule"] == pytest.approx(0.777232)
    assert fc._rule_splits(_sidecar(run, RULE_ID)["values"]) == (30.23, "leaf", (0.47, "leaf", "leaf"))


# --- each kind of disagreement is rebuilt ------------------------------------------------

@pytest.mark.parametrize("label, other, named", [
    ("Learned rule", 0.7855, "the learned rule value"),
    ("Treat all", 0.7879, "the treat all value"),
    ("Treat none", 0.7607, "the treat none value"),
])
def test_a_value_of_another_fit_is_rebuilt_from_the_record(run: Path, label, other, named) -> None:
    record = _sidecar(run, VALUES_ID)
    for row in record["values"]:
        if row["label"] == label:
            row["estimate"] = other
    _write_sidecar(run, VALUES_ID, record)
    outcome = _display_step(run)[VALUES_ID]
    assert outcome["generated"] is True
    assert named in outcome["reason"] and "rebuilt from results.estimates.M7" in outcome["reason"]
    assert _estimates(run) == pytest.approx({
        "Learned rule": 0.777232, "Treat all": 0.779085, "Treat none": 0.748386,
        "Best constant rule": 0.779085, "Value gain vs. best constant": -0.001852,
    })
    # The Analyst's version is kept beside the run, with the value it showed.
    assert _kept(run) == ["fig_" + VALUES_ID + ".json", VALUES_ID + ".pdf"]
    kept = json.loads((run / fc.ENGINE_FIGURE_ARCHIVE / ("fig_" + VALUES_ID + ".json")).read_text())
    assert {row["label"]: row["estimate"] for row in kept["values"]}[label] == other
    # A second pass finds a figure of the record and changes nothing.
    again = _display_step(run)[VALUES_ID]
    assert again["generated"] is False and len(_kept(run)) == 2


def test_an_interval_that_does_not_hold_its_own_point_is_rebuilt(run: Path) -> None:
    # Round 92 and 93: the value gain's interval drawn beside the learned rule.
    record = _sidecar(run, VALUES_ID)
    for row in record["values"]:
        if row["label"] == "Learned rule":
            row["ci_lower"], row["ci_upper"] = -0.00588, 0.00089
    _write_sidecar(run, VALUES_ID, record)
    outcome = _display_step(run)[VALUES_ID]
    assert outcome["generated"] is True
    assert "an interval that does not hold its own point (learned rule)" in outcome["reason"]
    rows = {row["label"]: row for row in _sidecar(run, VALUES_ID)["values"]}
    assert rows["Learned rule"].get("ci_lower") is None
    gain = rows["Value gain vs. best constant"]
    assert gain["ci_lower"] <= gain["estimate"] <= gain["ci_upper"]


@pytest.mark.parametrize("figure_id", [VALUES_ID, RULE_ID])
def test_more_rows_than_the_test_split_it_names_is_rebuilt(run: Path, figure_id: str) -> None:
    record = _sidecar(run, figure_id)
    record["partition"], record["n"] = "test", 14042
    record["note"] = "sample: held-out test split (n = 14,042)."
    _write_sidecar(run, figure_id, record)
    outcome = _display_step(run)[figure_id]
    assert outcome["generated"] is True
    assert "more rows than the test split it names" in outcome["reason"]
    rebuilt = _sidecar(run, figure_id)
    assert rebuilt["n"] == 15518
    assert "analytic sample (n = 15,518)" in rebuilt["note"]
    # The sentence the old repair wrote can no longer be written here.
    assert "out of the 2,941" not in rebuilt["note"] and "14,042" not in rebuilt["note"]


def test_a_rule_with_other_splits_is_rebuilt_from_the_recorded_rule(run: Path) -> None:
    record = _sidecar(run, RULE_ID)
    record["values"] = json.loads(json.dumps(OTHER_RULE))
    _write_sidecar(run, RULE_ID, record)
    outcome = _display_step(run)[RULE_ID]
    assert outcome["generated"] is True
    assert "it draws other splits than the recorded rule" in outcome["reason"]
    assert "rebuilt from results.estimates.M6.policy_rule_text" in outcome["reason"]
    assert fc._rule_splits(_sidecar(run, RULE_ID)["values"]) == (30.23, "leaf", (0.47, "leaf", "leaf"))
    assert _kept(run) == ["fig_" + RULE_ID + ".json", RULE_ID + ".pdf"]
    kept = json.loads((run / fc.ENGINE_FIGURE_ARCHIVE / ("fig_" + RULE_ID + ".json")).read_text())
    assert kept["values"]["threshold"] == -0.37
    assert _display_step(run)[RULE_ID]["generated"] is False


# --- what is not a disagreement ----------------------------------------------------------

def test_wording_and_unprinted_digits_are_not_a_disagreement(run: Path) -> None:
    values = _sidecar(run, VALUES_ID)
    for row in values["values"]:
        if row["label"] == "Learned rule":
            row["estimate"] = 0.7774               # prints as .777, like the record
    _write_sidecar(run, VALUES_ID, values)
    rule = _sidecar(run, RULE_ID)

    def reword(node: dict) -> None:
        if node.get("leaf"):
            node["action"] = "Treat" if node.get("action") == "Prioritize" else "Do not treat"
            return
        node["feature"] = "Another label for " + str(node.get("feature"))
        node["threshold"] = float(node["threshold"]) + 0.004
        reword(node["left"])
        reword(node["right"])

    reword(rule["values"])
    _write_sidecar(run, RULE_ID, rule)
    before = {figure_id: (run / ("fig_" + figure_id + ".json")).read_bytes()
              for figure_id in (VALUES_ID, RULE_ID)}
    outcomes = _display_step(run)
    for figure_id in (VALUES_ID, RULE_ID):
        assert outcomes[figure_id]["generated"] is False
        assert (run / ("fig_" + figure_id + ".json")).read_bytes() == before[figure_id]
    assert _kept(run) == []


def test_a_rule_text_that_cannot_be_parsed_gives_no_verdict(run: Path) -> None:
    record = _sidecar(run, RULE_ID)
    record["values"] = json.loads(json.dumps(OTHER_RULE))
    _write_sidecar(run, RULE_ID, record)
    before = (run / ("fig_" + RULE_ID + ".json")).read_bytes()
    results = _results()
    results["estimates"]["M6"]["policy_rule_text"] = "gibberish that is not a rule"
    outcome = _display_step(run, results)[RULE_ID]
    assert outcome["generated"] is False
    assert (run / ("fig_" + RULE_ID + ".json")).read_bytes() == before
    assert _kept(run) == []


def test_a_record_without_values_gives_no_verdict(run: Path) -> None:
    record = _sidecar(run, VALUES_ID)
    record["values"][0]["estimate"] = 0.5
    _write_sidecar(run, VALUES_ID, record)
    before = (run / ("fig_" + VALUES_ID + ".json")).read_bytes()
    results = _results()
    results["estimates"]["M7"] = {"status": "not_run"}
    outcome = _display_step(run, results)[VALUES_ID]
    assert outcome["generated"] is False
    assert (run / ("fig_" + VALUES_ID + ".json")).read_bytes() == before


# --- the comparison of two rules ---------------------------------------------------------

def test_two_rules_are_the_same_when_their_splits_are() -> None:
    leaf = {"leaf": True, "action": "x"}
    one = {"threshold": 30.23, "feature": "a", "left": leaf,
           "right": {"threshold": 0.47, "feature": "b", "left": leaf, "right": leaf}}
    same = {"threshold": 30.2304, "feature": "other words", "left": {"leaf": True, "action": "y"},
            "right": {"threshold": 0.474, "feature": "b", "left": leaf, "right": leaf}}
    assert fc._same_splits(fc._rule_splits(one), fc._rule_splits(same))
    for other in (
        {"threshold": 30.24, "feature": "a", "left": leaf, "right": one["right"]},   # another cut
        {"threshold": 30.23, "feature": "a", "left": one["right"], "right": leaf},   # mirrored
        {"threshold": 30.23, "feature": "a", "left": leaf, "right": leaf},           # shallower
        leaf,
        {"threshold": None, "feature": "a", "left": leaf, "right": leaf},
    ):
        assert not fc._same_splits(fc._rule_splits(one), fc._rule_splits(other))
    assert fc._same_splits(fc._rule_splits(leaf), fc._rule_splits({"leaf": True}))


def test_the_other_figure_kinds_are_repaired_as_before() -> None:
    # The two new branches are the only place the new verdicts are asked for.
    source = (ROOT / "src" / "figure_contract.py").read_text(encoding="utf-8")
    assert source.count("_policy_values_disagreement(sidecar") == 1
    assert source.count("_policy_tree_disagreement(sidecar") == 1
    assert source.count("_keep_a_copy_of_the_recorded_figure(output_dir, entry)") == 1


# --- the fresh-context review of 2026-11-11 (the third of the trial) ---------------------
#
# It found figures that were wrong and kept (other row labels, a wrong value
# gain, a record that says no rule was learned), figures that were right and
# rebuilt (a threshold under another key, values given with two decimals), a
# rebuild that could repeat on every pass, and a failed rebuild that left
# copies behind. Each is a case here.

def _set_row(folder: Path, row_label: str, /, **changes) -> None:
    record = _sidecar(folder, VALUES_ID)
    for row in record["values"]:
        if row["label"] == row_label:
            row.update(changes)
    _write_sidecar(folder, VALUES_ID, record)


@pytest.mark.parametrize("label, words, named", [
    ("Learned rule", "Learned policy", "the learned rule value"),
    ("Treat all", "Treat everyone", "the treat all value"),
    ("Treat none", "Treat no one", "the treat none value"),
    ("Best constant rule", "Best constant policy", "the best constant value"),
])
def test_a_row_is_matched_by_the_words_of_its_label(run: Path, label, words, named) -> None:
    _set_row(run, label, label=words, estimate=0.7955)
    outcome = _display_step(run)[VALUES_ID]
    assert outcome["generated"] is True and named in outcome["reason"]


def test_a_wrong_value_gain_or_interval_is_rebuilt(run: Path) -> None:
    gain = "Value gain vs. best constant"
    _set_row(run, gain, estimate=0.0124)
    outcome = _display_step(run)[VALUES_ID]
    assert outcome["generated"] is True and "the value gain value" in outcome["reason"]
    _set_row(run, gain, ci_lower=-0.0200, ci_upper=0.0300)
    outcome = _display_step(run)[VALUES_ID]
    assert outcome["generated"] is True and "the value gain's interval" in outcome["reason"]
    assert _estimates(run)[gain] == pytest.approx(-0.001852)


def test_a_row_the_record_cannot_name_is_not_judged(run: Path) -> None:
    record = _sidecar(run, VALUES_ID)
    record["values"].append({"label": "Random assignment", "estimate": 0.5, "panel": 1})
    _write_sidecar(run, VALUES_ID, record)
    assert _display_step(run)[VALUES_ID]["generated"] is False


def test_values_given_with_two_decimals_are_the_records_values(run: Path) -> None:
    for label, shown in (("Learned rule", 0.78), ("Treat all", 0.78), ("Treat none", 0.75),
                         ("Best constant rule", 0.78)):
        _set_row(run, label, estimate=shown)
    before = (run / ("fig_" + VALUES_ID + ".json")).read_bytes()
    assert _display_step(run)[VALUES_ID]["generated"] is False
    assert (run / ("fig_" + VALUES_ID + ".json")).read_bytes() == before
    _set_row(run, "Learned rule", estimate=0.79)          # .777 does not round to .79
    assert _display_step(run)[VALUES_ID]["generated"] is True


@pytest.mark.parametrize("drawn, recorded, same", [
    (0.7772, 0.777232, True), (0.7774, 0.777232, True), (0.78, 0.777232, True),
    (0.777, 0.777232, True), (0.79, 0.777232, False), (0.7855, 0.777232, False),
    (0.776, 0.777232, False), (-0.0019, -0.001852, True), (0.0, 0.0004, True),
])
def test_when_a_drawn_value_is_the_records_value(drawn, recorded, same) -> None:
    assert fc._value_agrees(drawn, recorded) is same


@pytest.mark.parametrize("key", ["cut", "split_point"])
def test_a_threshold_under_another_key_is_still_a_split(run: Path, key: str) -> None:
    record = _sidecar(run, RULE_ID)

    def rename(node: dict) -> None:
        if node.get("leaf"):
            return
        node[key] = node.pop("threshold")
        rename(node["left"])
        rename(node["right"])

    rename(record["values"])
    _write_sidecar(run, RULE_ID, record)
    before = (run / ("fig_" + RULE_ID + ".json")).read_bytes()
    assert _display_step(run)[RULE_ID]["generated"] is False
    assert (run / ("fig_" + RULE_ID + ".json")).read_bytes() == before


def test_a_record_that_says_no_rule_was_learned_is_one_leaf(run: Path) -> None:
    results = _results()
    results["estimates"]["M6"]["policy_rule_text"] = "No meaningful targeting rule"
    # The Analyst's figure still shows two splits: rebuilt as the one leaf.
    outcome = _display_step(run, results)[RULE_ID]
    assert outcome["generated"] is True
    assert "it draws other splits than the recorded rule" in outcome["reason"]
    values = _sidecar(run, RULE_ID)["values"]
    assert values.get("leaf") is True and fc._rule_splits(values) == "leaf"
    # And the one leaf is a figure of that record.
    assert _display_step(run, results)[RULE_ID]["generated"] is False


def test_a_rebuild_that_fails_puts_the_recorded_figure_back(run: Path, monkeypatch) -> None:
    _set_row(run, "Learned rule", estimate=0.7855)
    names = ("fig_" + VALUES_ID + ".json", VALUES_ID + ".pdf")
    before = {name: (run / name).read_bytes() for name in names}

    def half_a_figure(**kwargs) -> None:
        for name in names:
            (run / name).write_bytes(b"half written")
        raise RuntimeError("the plot failed after it began to write")

    monkeypatch.setitem(
        fc.FALLBACK_BUILDERS, "policy_values_plot",
        lambda entry, results, data_report, labels, family: (half_a_figure, {}),
    )
    for _ in range(3):                                # however often the step runs
        outcome = _display_step(run)[VALUES_ID]
        assert outcome["generated"] is False
        assert {name: (run / name).read_bytes() for name in names} == before
        assert _kept(run) == []
        assert not (run / fc.ENGINE_FIGURE_ARCHIVE).exists()


def test_the_hosts_own_figure_is_never_rebuilt_again(tmp_path: Path, monkeypatch) -> None:
    # A bootstrap interval need not hold its point. The host draws what the
    # record holds, and that figure must read as a figure of the record.
    monkeypatch.setattr(fc, "_registry_labels", lambda output_dir, data_report: dict(LABELS))
    task = next(key for key, family in fc._FAMILY_BY_TASK_TYPE.items() if family == "itr")
    (tmp_path / "research_spec.json").write_text(json.dumps({"task_type": task}))
    (tmp_path / "data_report.json").write_text(json.dumps(
        {"analytic_n": 15518, "n_train": 12577, "n_test": 2941, "original_n": 23503}
    ))
    results = _results()
    results["estimates"]["M7"].update(gain_ci_lower=0.0010, gain_ci_upper=0.0020)
    assert _display_step(tmp_path, results)[VALUES_ID]["generated"] is True
    for _ in range(3):
        assert _display_step(tmp_path, results)[VALUES_ID]["generated"] is False
    assert _kept(tmp_path) == []


@pytest.mark.parametrize("covariates", [3, None, "X1SES", {"a": 1}])
def test_an_odd_covariate_record_takes_nothing_down(run: Path, covariates) -> None:
    record = _sidecar(run, RULE_ID)
    record["values"] = json.loads(json.dumps(OTHER_RULE))
    _write_sidecar(run, RULE_ID, record)
    results = _results()
    results["estimates"]["M6"]["rule_covariates_used"] = covariates
    outcomes = _display_step(run, results)             # must not raise
    assert set(outcomes) >= {VALUES_ID, RULE_ID}
    assert outcomes[VALUES_ID]["generated"] is False


@pytest.mark.parametrize("figure_id, method", [(VALUES_ID, "M7"), (RULE_ID, "M6")])
def test_a_rebuild_prints_the_flow_records_n_when_the_method_records_none(
    run: Path, figure_id: str, method: str,
) -> None:
    # The host's builder falls back to the analytic n. When the method records
    # no n, the flow record's evaluated stage (after trimming) is the n the
    # paper's own flow sentence states: round 1's ho_itr has 17,335 analytic
    # rows and 11,277 evaluated.
    record = _sidecar(run, figure_id)
    record["partition"], record["n"] = "test", 14042
    _write_sidecar(run, figure_id, record)
    results = _results()
    results["estimates"]["M7"].pop("n")
    results["participant_flow"] = {"stages": {"evaluated": {"n": 11277}}}
    assert _display_step(run, results)[figure_id]["generated"] is True
    rebuilt = _sidecar(run, figure_id)
    assert rebuilt["n"] == 11277 and "(n = 11,277)" in rebuilt["note"]


def test_a_methods_own_n_wins_over_the_flow_record(run: Path) -> None:
    record = _sidecar(run, VALUES_ID)
    record["partition"], record["n"] = "test", 14042
    _write_sidecar(run, VALUES_ID, record)
    results = _results()                               # M7.n is 15,518
    results["participant_flow"] = {"stages": {"evaluated": {"n": 11277}}}
    assert _display_step(run, results)[VALUES_ID]["generated"] is True
    assert _sidecar(run, VALUES_ID)["n"] == 15518
    assert fc._flow_evaluated_n(results, "M7") is None
    assert fc._flow_evaluated_n({"estimates": {"M7": {}}}, "M7") is None
