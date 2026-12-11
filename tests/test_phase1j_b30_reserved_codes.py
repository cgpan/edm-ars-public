"""Batch 30: the extraction reads a reserved code as "no value" by the variable's range.

The host's extraction masked -8 and -9 in every continuous variable and nothing
else, because -1 to -4 are real values of some composite scores. Any other
reserved code stayed in the extract as a number. In the HSLS:09 mathematics
self-efficacy scale that is -7 ("Item legitimate skip/NA": the scale is set
to -7 for a student who was not taking a fall mathematics class), for 2,113
students: later code read it as the scale value -7, below any median, and in
four recorded Phase 1j runs every one of those students with an outcome
stood in the control group of a contrast on self-efficacy.

The registry gives every continuous variable its range of real values. From
this batch a WHOLE NEGATIVE number BELOW that range is read as no value, in
that variable; a number inside the range is a value whatever it is; and the
manifest says which codes were emptied in which column and how many cells
each held. No registry entry is changed for it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from src import data_extraction
from src.data_extraction import extract_analytic_input

ROOT = Path(__file__).resolve().parents[1]


def _fixture(tmp_path: Path) -> tuple[Path, dict, dict]:
    frame = pd.DataFrame(
        {
            # A scale whose range starts at -2.92. Below it and whole: -7 (two
            # cells), -8, -9 and -3. Below it and not whole: -2.93, a value.
            "EFF": [-7.0, 0.10, -1.00, -8.0, 1.25, -7.0, -9.0, -2.92, -3.0, -2.93],
            # No range in the registry: -7, -3 and -1 are numbers of this score.
            "GAIN": [-7.0, 3.0, -1.0, -8.0, 0.0, 2.0, 5.0, -7.0, -3.0, 4.0],
            # A grade-point average: it cannot be negative.
            "GPA": [-1.0, 0.0, 2.5, 4.0, -6.0, 1.0, -9.0, 3.0, 0.5, 4.5],
            "OUT": ["Yes", "No", "Yes", "Yes", "Missing", "No", "Yes", "No", "Yes", "No"],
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
                "continuous": [
                    {"name": "EFF", "type": "continuous", "range": [-2.92, 1.62]},
                    {"name": "GAIN", "type": "continuous"},
                    {"name": "GPA", "type": "continuous", "range": [0.0, 4.0]},
                ],
            },
        },
        "survey_design": {"cluster": {"id_variable": None, "reconstructed_from": []}},
    }
    spec = {"outcome_variable": "OUT", "predictor_set": ["EFF", "GAIN", "GPA"]}
    return raw, registry, spec


def _extract(tmp_path: Path):
    raw, registry, spec = _fixture(tmp_path)
    result = extract_analytic_input(
        dataset_name="hsls09_public",
        raw_path=str(raw),
        spec=spec,
        registry=registry,
        output_dir=str(tmp_path / "out"),
    )
    frame = pd.read_csv(result.path)
    manifest = json.loads(Path(result.manifest_path).read_text())
    return frame, manifest


def test_a_whole_negative_number_below_the_range_becomes_empty(tmp_path: Path) -> None:
    frame, _manifest = _extract(tmp_path)
    # Two cells at -7, one each at -8, -9 and -3: five students with no value.
    assert int(frame["EFF"].isna().sum()) == 5
    assert not frame["EFF"].isin([-7.0, -3.0]).any()
    # The real values stay: the lower end itself, -1.00 inside the range,
    # and -2.93, which is below a range end rounded to two places.
    assert sorted(frame["EFF"].dropna().tolist()) == [-2.93, -2.92, -1.0, 0.1, 1.25]
    # A grade-point average at -1 or -6 is no value; 4.5 is above the range
    # and stays what the file says.
    assert int(frame["GPA"].isna().sum()) == 3
    assert sorted(frame["GPA"].dropna().tolist()) == [0.0, 0.5, 1.0, 2.5, 3.0, 4.0, 4.5]


def test_the_same_number_stays_a_value_where_the_registry_gives_no_range(
    tmp_path: Path,
) -> None:
    frame, _manifest = _extract(tmp_path)
    # GAIN has no range: its two -7 and its -3 are values; only -8 goes.
    assert int((frame["GAIN"] == -7.0).sum()) == 2
    assert int((frame["GAIN"] == -3.0).sum()) == 1
    assert int(frame["GAIN"].isna().sum()) == 1
    # -1 is never a reserved code by a general list.
    assert int((frame["GAIN"] == -1.0).sum()) == 1
    assert int((frame["EFF"] == -1.0).sum()) == 1


def test_the_manifest_says_which_codes_were_emptied_and_below_which_range(
    tmp_path: Path,
) -> None:
    _frame, manifest = _extract(tmp_path)
    eff = manifest["columns"]["EFF"]
    assert eff["reserved_code_cells"] == {"-9": 1, "-8": 1, "-7": 2, "-3": 1}
    assert eff["reserved_below"] == -2.92
    assert eff["n_missing"] == 5
    assert "own_missing_codes" not in eff
    gain = manifest["columns"]["GAIN"]
    assert gain["reserved_code_cells"] == {"-8": 1}
    assert "reserved_below" not in gain
    assert gain["n_missing"] == 1
    gpa = manifest["columns"]["GPA"]
    assert gpa["reserved_code_cells"] == {"-9": 1, "-6": 1, "-1": 1}
    assert gpa["reserved_below"] == 0.0
    assert "a whole negative number below the range" in manifest["missing_rule_numeric"]


def test_reserved_below_reads_a_continuous_variables_two_number_range_and_nothing_else() -> None:
    registry_range = data_extraction.registry_range
    assert registry_range({"type": "continuous", "range": [-2.92, 1.62]}) == (-2.92, 1.62)
    assert registry_range({"type": "categorical", "range": [1, 4]}) is None
    assert registry_range({"type": "continuous", "range": [True, 4]}) is None
    assert registry_range(None) is None
    reserved_below = data_extraction.reserved_below
    assert reserved_below({"type": "continuous", "range": [-2.92, 1.62]}) == -2.92
    assert reserved_below({"type": "Continuous", "range": (0, 4)}) == 0.0
    assert reserved_below({"type": "categorical", "range": [1, 4]}) is None
    assert reserved_below({"type": "continuous"}) is None
    assert reserved_below({"type": "continuous", "range": [-2.92]}) is None
    assert reserved_below({"type": "continuous", "range": ["low", "high"]}) is None
    assert reserved_below({"type": "continuous", "range": [True, 4]}) is None
    assert reserved_below({}) is None
    assert reserved_below(None) is None

    numbers = pd.Series([-7.0, -1.0, -2.93, 0.5, -8.0, float("nan"), -3.0])
    entry = {"type": "continuous", "range": [-2.92, 1.62]}
    assert data_extraction.reserved_mask(numbers, entry).tolist() == [
        True, False, False, False, True, False, True,
    ]
    # With no range only the two general codes and the variable's own.
    assert data_extraction.reserved_mask(numbers, {"type": "continuous"}).tolist() == [
        False, False, False, False, True, False, False,
    ]
    own = {"type": "continuous", "codebook": {"missing_codes": [-7]}}
    assert data_extraction.reserved_mask(numbers, own).tolist() == [
        True, False, False, False, True, False, False,
    ]


def test_own_missing_codes_reads_only_the_codebook_block() -> None:
    own_missing_codes = data_extraction.own_missing_codes
    assert own_missing_codes({"codebook": {"missing_codes": [-7, "-8", -9, "x", -7]}}) == [
        -9.0,
        -8.0,
        -7.0,
    ]
    assert own_missing_codes({"missing_codes": [-7]}) == []
    assert own_missing_codes({"codebook": "see the page"}) == []
    assert own_missing_codes({}) == []
    assert own_missing_codes(None) == []


def _entries(node, found):
    if isinstance(node, dict):
        if isinstance(node.get("name"), str) and "type" in node:
            found[node["name"]] = node
        for value in node.values():
            _entries(value, found)
    elif isinstance(node, list):
        for value in node:
            _entries(value, found)
    return found


def test_every_continuous_variable_of_the_two_registries_has_the_range_the_rule_reads() -> None:
    """The rule leans on the registries as they are; this batch changes no entry of them.

    Surveyed on the two public-use files by the builder (reviews/n29/b30r2/):
    in HSLS:09 each range's lower end is the smallest real value in the
    file; in ELS:2002 each but BYMATHSE's, which is rounded to two places
    (422 real values just below it, 1,033 just above). The whole negative
    numbers below a range are -9, -8, -7, -6 and -1 in HSLS:09 and -9, -8
    and -4 in ELS:2002, and no other number.
    """
    reserved_below = data_extraction.reserved_below
    counts = {}
    for name in ("hsls09_public.yaml", "els_2002.yaml"):
        registry = yaml.safe_load(
            (ROOT / "data_registry" / "datasets" / name).read_text(encoding="utf-8")
        )
        entries = _entries(registry, {})
        continuous = {key: entry for key, entry in entries.items() if entry.get("type") == "continuous"}
        without = sorted(key for key, entry in continuous.items() if reserved_below(entry) is None)
        assert without == [], (name, without)
        counts[name] = len(continuous)
        if name == "hsls09_public.yaml":
            assert reserved_below(entries["X1MTHEFF"]) == -2.92
            assert reserved_below(entries["X1SCHOOLBEL"]) == -4.35  # -4.00 is a score there
            assert reserved_below(entries["X3TGPAACAD"]) == 0.25
    assert counts == {"hsls09_public.yaml": 51, "els_2002.yaml": 11}


def test_the_general_words_for_a_datasets_reserved_codes() -> None:
    """In code, not in a file under data_registry/: nothing there changes."""
    words = data_extraction.reserved_code_words("hsls09_public")
    assert words == {
        "-7": "item legitimate skip or not applicable",
        "-8": "unit non-response",
        "-9": "missing",
    }
    # A dataset the table does not name gives no words: a reason is then
    # given by its code.
    assert data_extraction.reserved_code_words("els_2002") == {}
    assert data_extraction.reserved_code_words("no such dataset") == {}
    # The caller gets a copy; the table is not changed through it.
    words["-7"] = "changed"
    assert data_extraction.reserved_code_words("hsls09_public")["-7"] == "item legitimate skip or not applicable"
    assert not (ROOT / "data_registry" / "reserved_code_words.yaml").exists()
