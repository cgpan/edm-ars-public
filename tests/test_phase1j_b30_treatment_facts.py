"""Batch 30: the host counts who has a treatment value, and checks the files.

In the 38 recorded causal runs of Phase 1j the data stage decided by itself
which students have a treatment value. 18 runs analysed students who have
none (an empty cell compared with the median is False, and the cast makes it
0; or an imputer filled the cell), 9 left out 117 students whose value is the
real scale value -1.00, and one released run split strictly above the median,
as its own refined spec worded it, where the pipeline's recipe and most
recorded specs split at or above. No run of the self-efficacy cells analysed
the 14,042 students who have an outcome and a value, in the arms 8,247 and
5,795.

From this batch the host counts those students and the arms from its own
extraction (src/treatment_facts.compute, written into data_manifest.json),
and the Data Engineer's validation compares the two design files with the
count on every execution of the data stage (check_files). Where the host
cannot count, the check fails closed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _spec(task_type: str = "causal_itr", operationalization: str = "median_split_binary") -> dict:
    return {
        "task_type": task_type,
        "outcome": {"variable": "OUT", "type": "binary"},
        "treatment": {"variable": "EFF", "operationalization": operationalization},
        "adjustment_set": ["GAIN"],
    }


def _frame() -> tuple[pd.DataFrame, dict]:
    """Twelve students. Two have no outcome; of the ten others three have no
    treatment value: two were at the code -7 and one cell was empty."""
    eff = [0.5, 0.1, 0.1, -1.0, 1.2, -0.3, 0.1, None, None, None, 0.9, -2.0]
    raw = [None, None, None, None, None, None, None, -7.0, -7.0, None, None, -8.0]
    out = [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, None, None]
    frame = pd.DataFrame({"EFF": eff, "OUT": out, "GAIN": np.arange(12.0)})
    frame.loc[11, "EFF"] = None  # the cell at -8 is empty after the extraction's masking
    codes = {"EFF": pd.Series(raw, dtype="float64")}
    return frame, codes


ENTRIES = {
    "EFF": {
        "name": "EFF",
        "type": "continuous",
        # -1.0 and -2.0 are scores of this scale; -7 and -8 lie below it.
        "range": [-2.5, 1.5],
        "codebook": {
            "missing_code_labels": {
                "-7": "was not taking a mathematics course in fall 2009",
                "-8": "gave no response on the scale",
            },
        },
    }
}


def test_the_host_counts_the_students_with_a_value_and_says_why_the_others_have_none() -> None:
    from src import treatment_facts as tf

    frame, codes = _frame()
    facts = tf.compute(frame, _spec(), raw_codes=codes, entries=ENTRIES)
    assert facts["countable"] is True
    assert facts["treatment_variable"] == "EFF" and facts["outcome_variable"] == "OUT"
    assert facts["n_rows"] == 12
    assert facts["n_with_outcome"] == 10
    assert facts["n_with_outcome_and_treatment_value"] == 7
    assert facts["n_with_outcome_no_treatment_value"] == 3
    # The student at -8 has no outcome and is in no count of reasons.
    assert facts["no_treatment_value_by_reason"] == [
        {"code": "-7", "n": 2, "label": "was not taking a mathematics course in fall 2009"},
        {"code": None, "n": 1, "label": "no value in the data file"},
    ]


def test_the_general_codes_get_the_codebooks_general_words_where_the_variable_has_none() -> None:
    """Every cell today: no entry of the registry gives words for one variable's codes."""
    from src import treatment_facts as tf

    frame, codes = _frame()
    frame.loc[5, "EFF"] = None  # one more student with an outcome and no value: at -8
    codes["EFF"].loc[5] = -8.0
    entries = {"EFF": {"type": "continuous", "range": [-2.5, 1.5]}}  # no words at all
    plain = tf.compute(frame, _spec(), raw_codes=codes, entries=entries)
    assert {entry["code"]: entry["label"] for entry in plain["no_treatment_value_by_reason"]} == {
        "-8": None, "-7": None, None: "no value in the data file",
    }
    worded = tf.compute(
        frame, _spec(), raw_codes=codes, entries=entries,
        general_labels={"-8": "unit non-response", "-9": "missing"},
    )
    by_code = {entry["code"]: entry["label"] for entry in worded["no_treatment_value_by_reason"]}
    assert by_code["-8"] == "unit non-response" and by_code["-7"] is None
    # Where the variable's own entry has words for a code, they come first.
    own = tf.compute(
        frame, _spec(), raw_codes=codes, entries=ENTRIES,
        general_labels={"-7": "item legitimate skip or not applicable", "-8": "unit non-response"},
    )
    by_code = {entry["code"]: entry["label"] for entry in own["no_treatment_value_by_reason"]}
    assert by_code["-7"] == "was not taking a mathematics course in fall 2009"
    assert by_code["-8"] == "gave no response on the scale"


def test_the_median_split_is_at_or_above_on_the_students_with_an_outcome_and_a_value() -> None:
    from src import treatment_facts as tf

    frame, codes = _frame()
    arms = tf.compute(frame, _spec(), raw_codes=codes, entries=ENTRIES)["arms"]
    assert arms["known"] is True
    # Sorted: -1.0, -0.3, 0.1, 0.1, 0.1, 0.5, 1.2. The median is 0.1; three sit on it.
    assert arms["median"] == pytest.approx(0.1)
    assert arms["n_on_the_median"] == 3
    assert (arms["n_treated"], arms["n_control"]) == (5, 2)
    # "Above" would have given 2 and 5: the released run that split so had
    # 4,723 treated where the spec's rule gives 8,247.
    assert "at or above" in arms["rule"]
    # The students without an outcome (0.9 and the one at -8) are not in it.
    assert arms["n_treated"] + arms["n_control"] == 7


def test_a_treatment_that_is_0_and_1_already_is_counted_as_it_stands() -> None:
    from src import treatment_facts as tf

    frame = pd.DataFrame(
        {
            "CREDIT": [0, 2, None, 1, 0, 0, None, 3],
            "ap_any": [0.0, 1.0, None, 1.0, 0.0, 0.0, None, 1.0],
            "OUT": [1, 1, 1, 0, 0, None, 0, 1],
        }
    )
    spec = {
        "task_type": "causal_soo",
        "outcome": {"variable": "OUT"},
        "treatment": {"variable": "ap_any", "operationalization": "CREDIT > 0"},
    }
    derived = {"ap_any": {"name": "ap_any", "type": "binary", "source_columns": ["CREDIT"]}}
    facts = tf.compute(
        frame, spec, derived=derived, entries={"CREDIT": {"type": "continuous", "range": [0, 3]}}
    )
    assert facts["derived"] is True and facts["source_column"] == "CREDIT"
    assert facts["n_with_outcome"] == 7
    assert facts["n_with_outcome_and_treatment_value"] == 5
    assert facts["no_treatment_value_by_reason"] == [
        {"code": None, "n": 2, "label": "no value in the data file"}
    ]
    assert (facts["arms"]["n_treated"], facts["arms"]["n_control"]) == (3, 2)


def test_no_facts_for_a_run_that_is_not_causal_and_an_open_no_for_one_the_host_cannot_count() -> None:
    from src import treatment_facts as tf

    frame, codes = _frame()
    assert tf.compute(frame, {**_spec(), "task_type": "prediction"}) is None
    absent = tf.compute(frame.drop(columns=["EFF"]), _spec())
    assert absent["countable"] is False and "EFF" in absent["why_not"]
    # A treatment that is neither a declared median split nor 0/1: the host
    # does not know how it is split, so it does not count, and the check
    # fails closed.
    unknown = tf.compute(
        frame, _spec(operationalization="tertiles"), raw_codes=codes, entries=ENTRIES
    )
    assert unknown["countable"] is False and unknown["arms"]["known"] is False
    assert "neither a declared median split of numbers nor a column of 0 and 1" in unknown["why_not"]


def test_the_host_counts_only_where_the_registry_lets_it_tell_a_value_from_a_code() -> None:
    """A number the host cannot place by the registry stops the count.

    By the registry the host can tell a value from a code in a continuous
    column with a range, once every number lies inside it, and in a column
    of 0 and 1. A code above a range (the way PISA and TIMSS code), a range
    rounded past the real values, and any number in a column with no range
    stop the count: counted as values, such students would stand in an arm
    and the files would be held to that count.
    """
    from src import treatment_facts as tf

    frame, codes = _frame()  # EFF holds -1.0 and 1.2 among its values
    # No entry, so no range: the numbers cannot be placed.
    no_range = tf.compute(frame, _spec(), raw_codes=codes, entries={"EFF": {"type": "continuous"}})
    assert no_range["countable"] is False and "arms" not in no_range
    assert "EFF has no registry range and holds numbers other than 0 and 1" in no_range["why_not"]
    assert tf.compute(frame, _spec(), raw_codes=codes)["countable"] is False  # no entry at all
    # A code above the range, as 99 in a variable of 0 to 10.
    above = frame.assign(EFF=frame["EFF"].where(frame.index != 0, 99.0))
    stopped = tf.compute(above, _spec(), raw_codes=codes, entries=ENTRIES)
    assert stopped["countable"] is False
    assert "EFF holds 1 numbers outside its registry range [-2.5, 1.5] after the extraction" in stopped["why_not"]
    # A range rounded past the real values (ELS:2002's BYMATHSE): a real
    # value just outside it stops the count too.
    rounded = tf.compute(
        frame, _spec(), raw_codes=codes, entries={"EFF": {"type": "continuous", "range": [-1.0, 1.0]}}
    )
    assert rounded["countable"] is False and "outside its registry range [-1, 1]" in rounded["why_not"]
    # The same frame inside its range is counted.
    assert tf.compute(frame, _spec(), raw_codes=codes, entries=ENTRIES)["countable"] is True

    # A derived 0/1 treatment: its source is placed the same way.
    derived_frame = pd.DataFrame(
        {
            "CREDIT": [0, 2, -5, 1, 0, 0, 3, 3],
            "ap_any": [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            "OUT": [1, 1, 1, 0, 0, 1, 0, 1],
        }
    )
    spec = {
        "task_type": "causal_soo",
        "outcome": {"variable": "OUT"},
        "treatment": {"variable": "ap_any", "operationalization": "CREDIT > 0"},
    }
    derived = {"ap_any": {"name": "ap_any", "type": "binary", "source_columns": ["CREDIT"]}}
    blocked = tf.compute(derived_frame, spec, derived=derived)
    assert blocked["countable"] is False
    assert "CREDIT has no registry range and holds numbers other than 0 and 1" in blocked["why_not"]
    ranged = tf.compute(
        derived_frame.assign(CREDIT=[0, 2, 0, 1, 0, 0, 3, 3]), spec, derived=derived,
        entries={"CREDIT": {"type": "continuous", "range": [0.0, 3.0]}},
    )
    assert ranged["countable"] is True
    # A source of 0 and 1 only needs no range.
    flag = tf.compute(derived_frame.assign(CREDIT=[0, 1, 0, 1, 0, 0, 1, 1]), spec, derived=derived)
    assert flag["countable"] is True
    # A labelled source counts by its labels: the extraction emptied the
    # missing-value labels by its list.
    labelled = derived_frame.assign(
        CREDIT=["None", "Some", None, "Some", "None", "None", "Some", "Some"],
        ap_any=[0.0, 1.0, None, 1.0, 0.0, 0.0, 1.0, 1.0],
    )
    worded = tf.compute(labelled, spec, derived=derived)
    assert worded["countable"] is True and worded["n_with_outcome_and_treatment_value"] == 7


# ---------------------------------------------------------------------------
# The files against the count
# ---------------------------------------------------------------------------

FACTS = {
    "schema": "treatment-facts/1",
    "countable": True,
    "treatment_variable": "EFF",
    "source_column": "EFF",
    "n_with_outcome": 17335,
    "n_with_outcome_and_treatment_value": 14042,
    "n_with_outcome_no_treatment_value": 3293,
    "arms": {
        "known": True,
        "rule": "median_split_binary: 1 where the value is at or above the median, 0 below",
        "median": 0.1,
        "n_treated": 8247,
        "n_control": 5795,
    },
}


def _files(n_treated: int, n_control: int, *, column: str = "EFF_binary") -> tuple[pd.DataFrame, pd.DataFrame]:
    values = np.array([1] * n_treated + [0] * n_control)
    frame = pd.DataFrame({column: values, "GAIN": np.arange(len(values), dtype=float)})
    cut = int(len(frame) * 0.8)
    return frame.iloc[:cut].reset_index(drop=True), frame.iloc[cut:].reset_index(drop=True)


def test_files_that_hold_the_hosts_students_in_the_hosts_arms_pass() -> None:
    from src import treatment_facts as tf

    train, test = _files(8247, 5795)
    report = {"analytic_n": 14042}
    assert tf.check_files(FACTS, train, test, report, _spec()) == []
    assert report["analytic_n"] == 14042
    assert not report.get("warnings")


def test_rows_with_no_treatment_value_in_the_files_fail_with_the_files_own_numbers() -> None:
    """18 recorded runs: 17,335 or 15,518 rows where 14,042 students have a value."""
    from src import treatment_facts as tf

    train, test = _files(8247, 9088)
    faults = tf.check_files(FACTS, train, test, {"analytic_n": 14042}, _spec())
    assert len(faults) == 1
    assert "hold 17,335 rows together" in faults[0]
    assert "14,042 of the 17,335 students with an outcome have a treatment value" in faults[0]
    assert "3,293 rows" in faults[0]
    assert "never imputed" in faults[0]


def test_students_with_a_value_left_out_fail_unless_the_report_accounts_for_each() -> None:
    """9 recorded runs: 13,925 rows, the 117 students at -1.00 left out."""
    from src import treatment_facts as tf

    train, test = _files(8200, 5725)
    faults = tf.check_files(FACTS, train, test, {"analytic_n": 13925}, _spec())
    assert len(faults) == 1
    assert "13,925 rows together, 117 fewer than the 14,042" in faults[0]
    assert "accounts for 0 of them" in faults[0]

    # A complete-case sample, counted: passes, and neither arm may be larger.
    report = {"analytic_n": 13925, "rows_dropped_missing_covariates": 117}
    assert tf.check_files(FACTS, train, test, report, _spec()) == []
    # A count that is not the shortfall does not account for it.
    faults = tf.check_files(
        FACTS, train, test, {"rows_dropped_missing_covariates": 100}, _spec()
    )
    assert len(faults) == 1 and "accounts for 100 of them" in faults[0]
    # With rows left out for a covariate an arm can only be smaller.
    train, test = _files(8300, 5625)
    faults = tf.check_files(
        FACTS, train, test, {"rows_dropped_missing_covariates": 117}, _spec()
    )
    assert len(faults) == 1 and "8,300 students at 1" in faults[0]
    assert "neither arm can be larger" in faults[0]


def test_every_row_kept_and_rows_reported_as_dropped_cannot_both_be_true() -> None:
    from src import treatment_facts as tf

    train, test = _files(8247, 5795)
    faults = tf.check_files(
        FACTS, train, test, {"analytic_n": 14042, "rows_dropped_missing_covariates": 500}, _spec()
    )
    assert len(faults) == 1
    assert "every one of the 14,042 students" in faults[0] and "500 rows were dropped" in faults[0]
    assert tf.check_files(
        FACTS, train, test, {"analytic_n": 14042, "rows_dropped_missing_covariates": 0}, _spec()
    ) == []


def test_the_right_rows_in_the_wrong_arms_fail() -> None:
    """One released run split strictly above: 4,723 treated in place of 8,247."""
    from src import treatment_facts as tf

    train, test = _files(4723, 9319)
    faults = tf.check_files(FACTS, train, test, {"analytic_n": 14042}, _spec())
    assert len(faults) == 1
    assert "4,723 students at 1 and 9,319 at 0" in faults[0]
    assert "the host counts 8,247 and 5,795" in faults[0]
    assert "at or above the median" in faults[0] and "median 0.1" in faults[0]


def test_a_treatment_column_that_is_not_0_and_1_fails() -> None:
    from src import treatment_facts as tf

    train, test = _files(8247, 5795)
    train = train.astype({"EFF_binary": "float64"})
    train.loc[0, "EFF_binary"] = 0.37  # an imputed value
    train.loc[1, "EFF_binary"] = np.nan
    faults = tf.check_files(FACTS, train, test, {"analytic_n": 14042}, _spec())
    assert len(faults) == 1
    assert "holds 2 cells that are neither 0 nor 1" in faults[0]

    renamed, test2 = _files(8247, 5795, column="SOMETHING_ELSE")
    faults = tf.check_files(FACTS, renamed, test2, {"analytic_n": 14042}, _spec())
    assert len(faults) == 1 and "EFF_binary" in faults[0]


def test_the_analysed_n_is_set_from_the_files_and_is_no_cause_of_a_retry() -> None:
    from src import treatment_facts as tf

    train, test = _files(8247, 5795)
    report = {"analytic_n": 17335}
    assert tf.check_files(FACTS, train, test, report, _spec()) == []
    assert report["analytic_n"] == 14042
    assert any("analytic_n set from the files" in line and "17335" in line for line in report["warnings"])


def test_where_the_host_could_not_count_the_check_fails_closed() -> None:
    from src import treatment_facts as tf

    train, test = _files(8247, 5795)
    for facts in (None, {}, {"countable": False, "why_not": "not a column of the extraction: EFF"}):
        faults = tf.check_files(facts, train, test, {}, _spec())
        assert len(faults) == 1 and "could not count" in faults[0]
    assert "not a column of the extraction: EFF" in tf.check_files(
        {"countable": False, "why_not": "not a column of the extraction: EFF"}, train, test, {}, _spec()
    )[0]
    # A run that is not causal has nothing to check.
    assert tf.check_files(None, train, test, {}, {"task_type": "prediction"}) == []


# ---------------------------------------------------------------------------
# In the extraction's manifest, and in the Data Engineer's own validation
# ---------------------------------------------------------------------------


def _extraction(tmp_path: Path, task_type: str = "causal_itr"):
    from src.data_extraction import extract_analytic_input

    n = 60
    rng = np.random.default_rng(30)
    eff = np.round(rng.normal(size=n), 2)
    eff[:6] = -7.0     # not taking a mathematics course
    eff[6:10] = -8.0   # unit non-response
    eff[10:12] = -1.0  # a real value of the scale
    out = np.where(np.arange(n) % 10 == 9, "Missing", np.where(rng.random(n) < 0.6, "Yes", "No"))
    frame = pd.DataFrame({"EFF": eff, "GAIN": rng.normal(size=n), "OUT": out})
    for index in range(40):
        frame[f"JUNK_{index}"] = index
    raw = tmp_path / "raw.csv"
    frame.to_csv(raw, index=False)
    registry = {
        "dataset_name": "toy",
        "variables": {
            "outcomes": [{"name": "OUT", "type": "categorical"}],
            "predictors": {
                "continuous": [
                    {
                        "name": "EFF",
                        "type": "continuous",
                        # -7 and -8 lie below the range; -1.0 is a score.
                        "range": [-5.0, 5.0],
                        "codebook": {
                            "missing_code_labels": {"-7": "was not taking the course"},
                        },
                    },
                    {"name": "GAIN", "type": "continuous"},
                ],
            },
        },
        "survey_design": {"cluster": {"id_variable": None, "reconstructed_from": []}},
    }
    spec = {
        "task_type": task_type,
        "outcome": {"variable": "OUT", "type": "binary"},
        "treatment": {"variable": "EFF", "operationalization": "median_split_binary"},
        "adjustment_set": ["GAIN"],
    }
    result = extract_analytic_input(
        dataset_name="hsls09_public",
        raw_path=str(raw),
        spec=spec,
        registry=registry,
        output_dir=str(tmp_path / "out"),
    )
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    return frame, spec, manifest, tmp_path / "out"


def test_the_extraction_writes_the_hosts_count_into_its_manifest(tmp_path: Path) -> None:
    raw, _spec_used, manifest, _out = _extraction(tmp_path)
    facts = manifest["treatment_facts"]
    with_outcome = raw["OUT"] != "Missing"
    no_value = raw["EFF"].isin([-7.0, -8.0])
    assert facts["countable"] is True
    assert facts["n_with_outcome"] == int(with_outcome.sum())
    assert facts["n_with_outcome_and_treatment_value"] == int((with_outcome & ~no_value).sum())
    by_code = {entry["code"]: entry for entry in facts["no_treatment_value_by_reason"]}
    assert by_code["-7"]["n"] == int((with_outcome & (raw["EFF"] == -7.0)).sum())
    assert by_code["-7"]["label"] == "was not taking the course"
    assert by_code["-8"]["n"] == int((with_outcome & (raw["EFF"] == -8.0)).sum())
    # The codebook's general words for the code (src.data_extraction.RESERVED_CODE_WORDS).
    assert by_code["-8"]["label"] == "unit non-response"
    assert manifest["columns"]["EFF"]["reserved_code_cells"] == {"-8": 4, "-7": 6}
    assert manifest["columns"]["EFF"]["reserved_below"] == -5.0
    values = raw.loc[with_outcome & ~no_value, "EFF"]
    assert facts["arms"]["median"] == pytest.approx(float(values.median()))
    assert facts["arms"]["n_treated"] == int((values >= values.median()).sum())
    # The two students at -1.00 have a value.
    assert int((values == -1.0).sum()) >= 1


def test_a_run_that_is_not_causal_has_no_treatment_facts_in_its_manifest(tmp_path: Path) -> None:
    _raw, _spec_used, manifest, _out = _extraction(tmp_path, task_type="prediction")
    assert "treatment_facts" not in manifest


def _data_engineer(out: Path, spec: dict):
    from src.agents.data_engineer import DataEngineer

    de = object.__new__(DataEngineer)

    class Ctx:
        pass

    class Adapter:
        def get_multilevel_warning(self):
            return None

    de.ctx = Ctx()
    de.ctx.output_dir = str(out)
    de.ctx.research_spec = spec
    de.ctx.log = []
    de.agent_name = "DataEngineer"
    de.dataset_adapter = Adapter()
    de._recode_issues = lambda: []
    return de


def _write_files(
    out: Path, extract: pd.DataFrame, median: float, *, keep_no_value: bool, pair: bool = False
) -> None:
    analysed = extract[extract["OUT"].notna()]
    if not keep_no_value:
        analysed = analysed[analysed["EFF"].notna()]
    # An empty cell compared with the median is False, and the cast makes it
    # 0: the students with no value end up in the control arm.
    coded = (analysed["EFF"] >= median).astype(int).to_numpy()
    columns = {"EFF_binary_0": 1 - coded, "EFF_binary_1": coded} if pair else {"EFF_binary": coded}
    design = pd.DataFrame({**columns, "GAIN": analysed["GAIN"].to_numpy()})
    outcome = pd.DataFrame({"OUT": (analysed["OUT"] == "Yes").astype(int).to_numpy()})
    cut = int(len(design) * 0.75)
    design.iloc[:cut].to_csv(out / "train_X.csv", index=False)
    design.iloc[cut:].to_csv(out / "test_X.csv", index=False)
    outcome.iloc[:cut].to_csv(out / "train_y.csv", index=False)
    outcome.iloc[cut:].to_csv(out / "test_y.csv", index=False)
    (out / "test_protected.csv").write_text("x\n", encoding="utf-8")


def test_the_data_engineers_validation_fails_files_that_hold_students_with_no_value(
    tmp_path: Path,
) -> None:
    _raw, spec, manifest, out = _extraction(tmp_path)
    extract = pd.read_csv(out / "analytic_input.csv")
    median = manifest["treatment_facts"]["arms"]["median"]
    expected = manifest["treatment_facts"]["n_with_outcome_and_treatment_value"]

    # The shape of 18 recorded runs: every student with an outcome is in.
    _write_files(out, extract, median, keep_no_value=True)
    report = _data_engineer(out, spec)._validate_outputs({"validation_passed": True})
    assert report["validation_passed"] is False
    faults = [line for line in report["warnings"] if "have a treatment value" in line]
    assert len(faults) == 1 and f"{expected} of the" in faults[0].replace(",", "")
    assert "host_check_defect" not in report  # the data code can repair this

    # The right files pass, and the analysed n is the files' rows.
    _write_files(out, extract, median, keep_no_value=False)
    report = _data_engineer(out, spec)._validate_outputs(
        {"validation_passed": True, "analytic_n": 999}
    )
    assert report["validation_passed"] is True
    assert report["analytic_n"] == expected
    # The record of the comparison is a file of its own; the data report,
    # whose every number becomes a key the Writer may print, gains none.
    assert "treatment_check" not in report
    record = json.loads((out / "treatment_check.json").read_text(encoding="utf-8"))
    assert record["passed"] is True and record["rows_in_files"] == expected
    assert record["host_n_treated"] == record["n_treated_in_files"]


def test_the_right_students_with_the_treatment_as_a_pair_of_dummy_columns_pass(
    tmp_path: Path,
) -> None:
    """The host collapses such a pair itself, after the data stage's validation.

    Three of the 38 recorded causal runs wrote the treatment so, one of them
    released with the host's students in the host's arms. The first cut of
    the check ran before that repair and knew one column: it would have sent
    that right run back and spent its one retry.
    """
    _raw, spec, manifest, out = _extraction(tmp_path)
    extract = pd.read_csv(out / "analytic_input.csv")
    median = manifest["treatment_facts"]["arms"]["median"]
    _write_files(out, extract, median, keep_no_value=False, pair=True)
    de = _data_engineer(out, spec)
    report = de._validate_outputs({"validation_passed": True})
    assert report["validation_passed"] is True, report.get("warnings")
    header = (out / "train_X.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "EFF_binary" in header and "EFF_binary_0" not in header
    assert any("EFF_binary" in str(line) for line in report["warnings"])  # the repair's note is kept
    # The run's log has the repair's line (the orchestrator, which wrote it
    # before, finds nothing left to repair).
    assert any("treatment-dummy repair applied" in str(entry.get("message")) for entry in de.ctx.log)


def test_a_dummy_pair_with_an_empty_cell_is_a_fault_of_the_files_and_no_crash(tmp_path: Path) -> None:
    """One column of the pair is 1 and the other empty: the repair's cast raises.

    Before the check ran the repair, such files got the retry for their
    empty cells. They still do: the validation says what is wrong and ends
    as a fault of the files, not as an error of the host.
    """
    _raw, spec, manifest, out = _extraction(tmp_path)
    extract = pd.read_csv(out / "analytic_input.csv")
    median = manifest["treatment_facts"]["arms"]["median"]
    _write_files(out, extract, median, keep_no_value=False, pair=True)
    train = pd.read_csv(out / "train_X.csv")
    row = train.index[train["EFF_binary_0"] == 1][0]
    train["EFF_binary_1"] = train["EFF_binary_1"].astype("float64")
    train.loc[row, "EFF_binary_1"] = np.nan
    train.to_csv(out / "train_X.csv", index=False)
    report = _data_engineer(out, spec)._validate_outputs({"validation_passed": True})
    assert report["validation_passed"] is False
    assert any(
        "pair of dummy columns that cannot be read as one 0/1 column" in str(line)
        for line in report["warnings"]
    )
    assert "host_check_defect" not in report


def test_an_uncountable_causal_run_is_stopped_before_the_data_stages_call(tmp_path: Path) -> None:
    _raw, spec, manifest, out = _extraction(tmp_path)
    de = _data_engineer(out, spec)
    assert de._uncountable_causal_run(spec) is None  # counted: the stage runs
    assert de._uncountable_causal_run(dict(spec, task_type="prediction")) is None
    manifest["treatment_facts"] = {"countable": False, "why_not": "the host's count raised KeyError: x"}
    (out / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = de._uncountable_causal_run(spec)
    assert report["validation_passed"] is False
    assert "the host's count raised KeyError" in report["host_check_defect"]
    assert "The data stage was not run" in report["host_check_defect"]
    # The stage's outputs that are cleared before each attempt hold the check's record.
    assert "treatment_check.json" in type(de).STAGE_OUTPUTS


def test_a_text_columns_own_reserved_code_is_no_value(tmp_path: Path) -> None:
    """A code the codebook reserves for one variable is no value whatever its type."""
    from src.data_extraction import extract_analytic_input

    frame = pd.DataFrame(
        {
            "GROUP": ["1", "2", "-7", "1", "2", "-7", "1", "2"],
            "OTHER": ["1", "2", "-7", "1", "2", "-7", "1", "2"],
            "OUT": ["Yes", "No", "Yes", "No", "Yes", "No", "Yes", "No"],
        }
    )
    for index in range(40):
        frame[f"JUNK_{index}"] = index
    raw = tmp_path / "raw.csv"
    frame.to_csv(raw, index=False)
    registry = {
        "dataset_name": "toy",
        "variables": {
            "outcomes": [{"name": "OUT", "type": "categorical"}],
            "predictors": {
                "categorical": [
                    {"name": "GROUP", "type": "categorical", "codebook": {"missing_codes": [-7]}},
                    {"name": "OTHER", "type": "categorical"},
                ],
            },
        },
        "survey_design": {"cluster": {"id_variable": None, "reconstructed_from": []}},
    }
    result = extract_analytic_input(
        dataset_name="hsls09_public",
        raw_path=str(raw),
        spec={"outcome_variable": "OUT", "predictor_set": ["GROUP", "OTHER"]},
        registry=registry,
        output_dir=str(tmp_path / "out"),
    )
    written = pd.read_csv(result.path, dtype=str)
    assert int(written["GROUP"].isna().sum()) == 2
    assert int(written["OTHER"].isna().sum()) == 0 and int((written["OTHER"] == "-7").sum()) == 2


def test_without_the_hosts_count_a_causal_run_fails_closed_as_the_hosts_defect(
    tmp_path: Path,
) -> None:
    _raw, spec, manifest, out = _extraction(tmp_path)
    extract = pd.read_csv(out / "analytic_input.csv")
    _write_files(out, extract, manifest["treatment_facts"]["arms"]["median"], keep_no_value=False)
    manifest.pop("treatment_facts")
    (out / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = _data_engineer(out, spec)._validate_outputs({"validation_passed": True})
    assert report["validation_passed"] is False
    assert "could not count" in report["host_check_defect"]
    # A prediction run reads no such count and is as it was.
    prediction = dict(spec, task_type="prediction")
    report = _data_engineer(out, prediction)._validate_outputs({"validation_passed": True})
    assert report["validation_passed"] is True and "host_check_defect" not in report


def test_the_orchestrator_ends_such_a_run_as_a_defect_of_the_host_with_no_retry(
    tmp_path: Path,
) -> None:
    from unittest.mock import MagicMock

    import src.orchestrator as orchestrator_module
    from src.context import PipelineContext
    from src.orchestrator import Orchestrator

    orch = object.__new__(Orchestrator)
    orch.ctx = PipelineContext(dataset_name="hsls09_public", raw_data_path="", output_dir=str(tmp_path))
    orch.ctx.research_spec = {"task_type": "causal_itr"}
    orch.findings_memory = MagicMock()
    orch.data_engineer = MagicMock()
    orch._save_checkpoint = MagicMock()
    orch._inject_skills = MagicMock()
    report = {
        "validation_passed": False,
        "analytic_n": 5000,
        "host_check_defect": "The host could not count the students who have a treatment value (x).",
    }
    with pytest.raises(orchestrator_module._HostCheckAbort):
        orch._validate_de_outputs(report)
    assert orch.data_engineer.run.call_count == 0
    assert orch.ctx.terminal_reason.startswith("host_check_defect: the count of the students")
    assert orch.findings_memory.add_run.call_count == 0
