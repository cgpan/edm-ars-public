"""Batch 53 (2026-11-22): the dataset stage's reader, ``src/dataset_reader.py``.

Class B: the reader's rules are new (US$0; nothing in a run calls it yet). Its
spec is the batch's note (``docs/b53_design.md`` in the review folder, whose
top block "After the look" holds over the rest; the look is
``reviews/n30/fresh_review_b53_note.md``).

Every fixture is a small synthetic file that the test writes into its own
``tmp_path``: SAV and ZSAV files with ``pyreadstat.write_sav``, the CSV and the
kinds that are only listed as bytes. No real dataset file is read. Names are
neutral or PISA- and TIMSS-like. Each fixture holds the trap named beside it:
an item about body weight; a unit number with "WGT" in its label; a test item
about weight; benchmark flags "... WITH 1ST PV" beside real plausible values;
a numbered questionnaire battery; unpadded replicate names beside padded ones;
a zone and a replicate code; a link file keyed only by a pair; an identifier
unique only within a parent; declared missing values and ranges; value labels
on missing codes only; a small CSV; and, from the look (S7), a weight family
whose labels differ, sums and counts of weights, a weight word inside a longer
word, continuous variables declared nominal, more candidates than the pair
cap, an index inside the name, an empty and a one-row subset, measure
"unknown", a string identifier, an identifier with its declared missing code
on some rows, a code labelled "Missing" but not declared.

The module is new, so on b119 every test here fails at the import; after the
batch they pass. Some pins hold the rules as written where they misfire (a
whole-number continuous variable declared nominal can be unique by chance; a
label that names a weight variable rather than a weight word is not read):
each says so, and the listing's comparer counts such cases, not these tests.
"""
from __future__ import annotations

import builtins
import bz2
import gzip
import io
import json
import lzma
import os
import re
import shutil
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
import pyreadstat
import pytest

from src import dataset_reader as dr

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sav(path: Path, columns: dict, *, labels=None, measure=None, formats=None,
         value_labels=None, missing=None, compress=False) -> Path:
    pyreadstat.write_sav(
        pd.DataFrame(columns),
        str(path),
        column_labels=labels or None,
        variable_measure=measure or None,
        variable_format=formats or None,
        variable_value_labels=value_labels or None,
        missing_ranges=missing or None,
        compress=compress,
    )
    return path


def _one(path: Path, subset=None) -> dict:
    return dr.describe([str(path)], subset=subset)["files"][0]


def _names(entries, key="name"):
    return [e[key] for e in entries]


def _single(record: dict, name: str) -> dict:
    for entry in record["candidates"]["identifier_search"]["single_column"]:
        if entry["name"] == name:
            return entry
    raise AssertionError(f"no single-column entry for {name}")


def _variable(record: dict, name: str) -> dict:
    for v in record["variables"]:
        if v["name"] == name:
            return v
    raise AssertionError(f"no variable {name}")


def _set_by_pattern(entries, pattern):
    hits = [e for e in entries if e["pattern"] == pattern]
    assert len(hits) == 1, (pattern, [e["pattern"] for e in entries])
    return hits[0]


# ---------------------------------------------------------------------------
# Fixtures (each a function writing one synthetic file)
# ---------------------------------------------------------------------------
US, OTHER = 8, 4  # rows with CNT=USA, rows with another country


def pisa_like_student(folder: Path, name: str = "STU_QQQ.SAV") -> Path:
    """PISA-like student file. Traps: the body-weight item (nominal, decimals);
    "Growth Mindset" (WT inside a word); the index inside the name (PV1MATH to
    PV10MATH); unpadded replicates W_FSTURWT1 to W_FSTURWT80 whose labels hold
    the number glued to WEIGHT; a numbered questionnaire battery."""
    n = US + OTHER
    cols = {
        "CNT": ["USA"] * US + ["QQZ"] * OTHER,
        "CNTSCHID": [84000101.0 + (i // 4) for i in range(n)],
        "CNTSTUID": [84012001.0 + i for i in range(n)],
        "W_FSTUWT": [12.5 + i * 0.25 for i in range(n)],
    }
    labels = {
        "CNT": "Country code 3-character",
        "CNTSCHID": "Intl. School ID",
        "CNTSTUID": "Intl. Student ID",
        "W_FSTUWT": "FINAL TRIMMED NONRESPONSE ADJUSTED STUDENT WEIGHT",
        "WB151Q01HA": "How much do you weigh? (body weight in kilograms)",
        "GROSAGR": "Growth Mindset (WLE)",
    }
    measure = {"CNT": "nominal", "CNTSCHID": "nominal", "CNTSTUID": "nominal",
               "W_FSTUWT": "scale", "WB151Q01HA": "nominal", "GROSAGR": "scale"}
    formats = {"CNTSCHID": "F8.0", "CNTSTUID": "F8.0", "W_FSTUWT": "F9.4",
               "WB151Q01HA": "F5.1", "GROSAGR": "F7.4"}
    for k in range(1, 81):
        cols[f"W_FSTURWT{k}"] = [10.0 + k * 0.01 + i * 0.5 for i in range(n)]
        labels[f"W_FSTURWT{k}"] = f"FINAL STUDENT REPLICATE BRR-FAY WEIGHT{k}"
        measure[f"W_FSTURWT{k}"] = "scale"
    for k in range(1, 11):
        cols[f"PV{k}MATH"] = [400.0 + k + i * 3.5 for i in range(n)]
        labels[f"PV{k}MATH"] = f"Plausible Value {k} in Mathematics"
        measure[f"PV{k}MATH"] = "scale"
    cols["WB151Q01HA"] = [55.5 + i * 1.3 for i in range(n)]
    cols["GROSAGR"] = [0.25 * i - 1.0 for i in range(n)]
    battery_labels = {1.0: "Strongly disagree", 2.0: "Disagree", 3.0: "Agree", 4.0: "Strongly agree"}
    value_labels = {}
    for k in range(1, 6):
        item = f"ST250Q0{k}JA"
        cols[item] = [float(1 + (i + k) % 4) for i in range(n)]
        labels[item] = f"Agree: statement {k}"
        measure[item] = "ordinal"
        formats[item] = "F1.0"
        value_labels[item] = battery_labels
    return _sav(folder / name, cols, labels=labels, measure=measure, formats=formats,
                value_labels=value_labels)


def timss_like_student(folder: Path, name: str = "bsgxxxm8.sav", compress: bool = False) -> Path:
    """TIMSS-like student file. Traps: benchmark flags "... WITH 1ST PV"
    (nominal, value labels on real codes) beside real plausible values; a
    weight family whose labels differ (WGTFAC1-3, WGTADJ1-3); a zone and a
    replicate code; a test item about weight; a unit number with "WGT" in its
    label; a labelled country code; IDSTUD with value labels on its missing
    code only (the code declared, on no row: an identifier needs a value on
    every row tested, must 1 of the diff review)."""
    n = 10
    ids = [7301001.0 + i for i in range(n)]
    cols = {
        "IDCNTRY": [840.0] * n,
        "IDSCHOOL": [5001.0 + (i // 5) for i in range(n)],
        "IDCLASS": [500101.0 + (i // 5) for i in range(n)],
        "IDSTUD": ids,
        "IDUNIT": [float(1 + i % 3) for i in range(n)],
        "TOTWGT": [21.5 + i for i in range(n)],
        "HOUWGT": [0.9 + i * 0.01 for i in range(n)],
        "SENWGT": [0.05 + i * 0.001 for i in range(n)],
        "JKZONE": [float(1 + i % 4) for i in range(n)],
        "JKREP": [float(i % 2) for i in range(n)],
        "MS52011": [float(i % 2) for i in range(n)],
    }
    labels = {
        "IDCNTRY": "*COUNTRY ID*",
        "IDSCHOOL": "*SCHOOL ID*",
        "IDCLASS": "*CLASS ID*",
        "IDSTUD": "*STUDENT ID*",
        "IDUNIT": "UNIT NUMBER FOR WGT ADJUSTMENT",
        "TOTWGT": "TOTAL STUDENT WEIGHT",
        "HOUWGT": "HOUSE WEIGHT",
        "SENWGT": "SENATE WEIGHT",
        "JKZONE": "JACKKNIFE ZONE",
        "JKREP": "JACKKNIFE REPLICATE CODE",
        "MS52011": "WEIGHT OF THE PARCELS (TEST ITEM)",
    }
    measure = {"IDCNTRY": "nominal", "IDSCHOOL": "nominal", "IDCLASS": "nominal",
               "IDSTUD": "nominal", "IDUNIT": "nominal", "TOTWGT": "scale",
               "HOUWGT": "scale", "SENWGT": "scale", "JKZONE": "nominal",
               "JKREP": "nominal", "MS52011": "nominal"}
    formats = {"IDCNTRY": "F3.0", "IDSCHOOL": "F4.0", "IDCLASS": "F6.0", "IDSTUD": "F8.0",
               "IDUNIT": "F3.0", "JKZONE": "F2.0", "JKREP": "F1.0", "MS52011": "F1.0"}
    value_labels = {
        "IDCNTRY": {840.0: "United States"},
        "IDSTUD": {99999999.0: "Omitted or invalid"},
        "MS52011": {0.0: "INCORRECT", 1.0: "CORRECT"},
    }
    missing = {"IDSTUD": [99999999.0]}
    for k, (part, word) in enumerate([("SCHOOL", "FACTOR"), ("CLASS", "FACTOR"), ("STUDENT", "FACTOR")], 1):
        cols[f"WGTFAC{k}"] = [1.0 + k + i * 0.1 for i in range(n)]
        labels[f"WGTFAC{k}"] = f"{part} WEIGHT {word}"
        measure[f"WGTFAC{k}"] = "scale"
    for k, part in enumerate(["SCHOOL", "CLASS", "STUDENT"], 1):
        cols[f"WGTADJ{k}"] = [1.0 + k * 0.5 + i * 0.01 for i in range(n)]
        labels[f"WGTADJ{k}"] = f"{part} WEIGHT ADJUSTMENT"
        measure[f"WGTADJ{k}"] = "scale"
    ordinals = ["1ST", "2ND", "3RD", "4TH", "5TH"]
    for k in range(1, 6):
        cols[f"BSMMAT0{k}"] = [480.0 + k + i * 2.5 for i in range(n)]
        labels[f"BSMMAT0{k}"] = f"{ordinals[k - 1]} PLAUSIBLE VALUE MATHEMATICS"
        measure[f"BSMMAT0{k}"] = "scale"
        formats[f"BSMMAT0{k}"] = "F8.2"
        cols[f"BSMIBM0{k}"] = [float(1 + (i % 5)) for i in range(n)]
        labels[f"BSMIBM0{k}"] = f"INTERN. MATH BENCH REACHED WITH {ordinals[k - 1]} PV"
        measure[f"BSMIBM0{k}"] = "nominal"
        formats[f"BSMIBM0{k}"] = "F1.0"
        value_labels[f"BSMIBM0{k}"] = {1.0: "BELOW LOW", 2.0: "LOW", 3.0: "INTERMEDIATE",
                                       4.0: "HIGH", 5.0: "ADVANCED"}
    return _sav(folder / name, cols, labels=labels, measure=measure, formats=formats,
                value_labels=value_labels, missing=missing, compress=compress)


def school_like(folder: Path) -> Path:
    """School-like file. Traps: sums and counts of weights (scale and nominal);
    "TOTAL STUDENT WEIGHT" against "TOTAL OF"; a label that names a weight
    variable, not a weight word; a continuous variable declared nominal with
    whole-number values (unique by chance) and one with decimals."""
    n = 6
    cols = {
        "IDSCHOOL": [5001.0 + i for i in range(n)],
        "SCHWGT": [3.25 + i for i in range(n)],
        "STOTWGTU": [180.5 + i * 7 for i in range(n)],
        "NSTUWGT": [30.0, 30.0, 25.0, 25.0, 28.0, 28.0],
        "WGTTOT": [90.75 + i for i in range(n)],
        "W_FSTUWT_SCH_SUM": [120.125 + i for i in range(n)],
        "W_FSTUWT_SCH_N": [31.0, 31.0, 27.0, 27.0, 29.0, 29.0],
        "BCDGTIHY": [1061.0, 1072.0, 1083.0, 1094.0, 1105.0, 1116.0],
        "BCBGHRSX": [6.5, 7.25, 6.5, 8.75, 7.25, 9.5],
    }
    labels = {
        "IDSCHOOL": "*SCHOOL ID*",
        "SCHWGT": "SCHOOL WEIGHT",
        "STOTWGTU": "SUM OF STUDENT WEIGHTS",
        "NSTUWGT": "NUMBER OF STUDENT WEIGHTS IN THE SCHOOL",
        "WGTTOT": "TOTAL OF CLASS WEIGHTS",
        "W_FSTUWT_SCH_SUM": "Sum of W_FSTUWT",
        "W_FSTUWT_SCH_N": "N of W_FSTUWT",
        "BCDGTIHY": "Total Instructional Hours per Year",
        "BCBGHRSX": "Hours of instruction per day",
    }
    measure = {"IDSCHOOL": "nominal", "SCHWGT": "scale", "STOTWGTU": "scale",
               "NSTUWGT": "nominal", "WGTTOT": "scale", "W_FSTUWT_SCH_SUM": "scale",
               "W_FSTUWT_SCH_N": "nominal", "BCDGTIHY": "nominal", "BCBGHRSX": "nominal"}
    formats = {"IDSCHOOL": "F4.0", "NSTUWGT": "F4.0", "W_FSTUWT_SCH_N": "F4.0",
               "BCDGTIHY": "F11.6", "BCBGHRSX": "F5.2"}
    return _sav(folder / "schoolfile.sav", cols, labels=labels, measure=measure, formats=formats)


def link_file(folder: Path) -> Path:
    """A link file keyed only by a pair: each student is linked to two teachers."""
    studs = [7301001.0, 7301001.0, 7301002.0, 7301002.0, 7301003.0, 7301003.0]
    teach = [600101.0, 600102.0, 600101.0, 600103.0, 600102.0, 600103.0]
    cols = {"IDSTUD": studs, "IDTEACH": teach, "MATWGT": [1.5, 1.5, 2.25, 2.25, 0.75, 0.75]}
    labels = {"IDSTUD": "*STUDENT ID*", "IDTEACH": "*TEACHER ID*", "MATWGT": "MATHEMATICS TEACHER WEIGHT"}
    measure = {"IDSTUD": "nominal", "IDTEACH": "nominal", "MATWGT": "scale"}
    formats = {"IDSTUD": "F8.0", "IDTEACH": "F6.0"}
    return _sav(folder / "linkfile.sav", cols, labels=labels, measure=measure, formats=formats)


def within_parent_file(folder: Path) -> Path:
    """An identifier unique only within a parent: a student number per school."""
    cols = {"IDSCHOOL": [5001.0] * 4 + [5002.0] * 4 + [5003.0] * 4,
            "STUDNUM": [1.0, 2.0, 3.0, 4.0] * 3,
            "SCORE": [500.5 + i for i in range(12)]}
    measure = {"IDSCHOOL": "nominal", "STUDNUM": "nominal", "SCORE": "scale"}
    labels = {"IDSCHOOL": "School number", "STUDNUM": "Student number within the school", "SCORE": "A score"}
    return _sav(folder / "withinparent.sav", cols, labels=labels, measure=measure,
                formats={"IDSCHOOL": "F4.0", "STUDNUM": "F2.0"})


def missing_codes_file(folder: Path) -> Path:
    """Declared missing values and a declared range (read only with
    user_missing=True); value labels on missing codes only; codes labelled
    like missing but not declared; a real code whose label holds "missing"."""
    n = 6
    cols = {
        "ITEMA": [1.0, 2.0, 1.0, 97.0, 98.0, 2.0],
        "ITEMB": [2101.0, 2102.0, 2103.0, 9995.0, 9997.0, 2104.0],
        "ITEMC": [1.0, 2.0, 97.0, 99.0, 1.0, 2.0],
        "ITEMD": [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        "STRV": ["AA", "BB", "ZZZ", "AA", "CC", "BB"],
    }
    labels = {"ITEMA": "An item", "ITEMB": "A code", "ITEMC": "Another item",
              "ITEMD": "Response flag", "STRV": "A text code"}
    measure = {c: "nominal" for c in cols}
    formats = {"ITEMA": "F2.0", "ITEMB": "F4.0", "ITEMC": "F2.0", "ITEMD": "F1.0"}
    value_labels = {
        "ITEMA": {1.0: "Yes", 2.0: "No", 97.0: "Not applicable", 98.0: "Invalid", 99.0: "Missing"},
        "ITEMB": {9995.0: "Not reached", 9997.0: "Omitted"},
        "ITEMC": {97.0: "Not Applicable", 98.0: "Invalid", 99.0: "Missing"},
        "ITEMD": {0.0: "No item response missing", 1.0: "At least one missing item response"},
    }
    missing = {"ITEMA": [97.0, 98.0, 99.0],
               "ITEMB": [9995.0, {"lo": 9996.0, "hi": 9999.0}],
               "STRV": ["ZZZ"]}
    return _sav(folder / "codes.sav", cols, labels=labels, measure=measure, formats=formats,
                value_labels=value_labels, missing=missing)


def small_csv(folder: Path, name: str = "small.csv") -> Path:
    """A small CSV: names only; rows hold values that must never reach the output."""
    path = folder / name
    path.write_text(
        "CNTSTUID,W_FSTUWT,W_FSTURWT1,W_FSTURWT2,PV1MATH,PV2MATH,ST250Q01JA,ST250Q02JA,GROSAGR\n"
        "84012001,12.583917,10.271934,10.381926,477.31928,481.82731,3,4,0.41729\n"
        "84012002,13.694028,11.382045,11.492037,489.42039,492.93842,2,1,-0.52831\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# The schema, as the module's docstring states it
# ---------------------------------------------------------------------------
def _schema_lines() -> dict[str, list[str]]:
    doc = dr.__doc__ or ""
    section = doc.split("Schema\n------\n", 1)[1].split("\nLimits\n------", 1)[0]
    lines = {}
    for line in section.splitlines():
        m = re.match(r"^    ([a-z_ (),\-]+): (.+)$", line)
        if m:
            lines[m.group(1)] = [k.strip() for k in m.group(2).split(",")]
    return lines


class _SchemaCheck:
    def __init__(self) -> None:
        self.schema = _schema_lines()
        self.seen: set[str] = set()

    def keys(self, name: str, obj) -> None:
        assert isinstance(obj, dict), (name, obj)
        assert list(obj) == self.schema[name], (name, list(obj), self.schema[name])
        self.seen.add(name)

    def host(self, obj) -> None:
        if isinstance(obj, dict):
            self.keys("host_only", obj)
            assert obj["host_only"] is True

    def output(self, out: dict) -> None:
        full = out["mode"] == "full"
        self.keys("output", out)
        self.keys("reader", out["reader"])
        self.keys("call (full)" if full else "call (counts-only)", out["call"])
        if full and out["call"]["subset"]:
            self.keys("call subset", out["call"]["subset"])
        self.keys("caps", out["caps"])
        for f in out["files"]:
            self.file(f, full)

    def file(self, f: dict, full: bool) -> None:
        prefix = "file (" if full else "file (counts-only, "
        if not f["read"]:
            self.keys(prefix + "listed)", f)
            return
        if "read_error" in f:
            self.keys(prefix + "not readable)", f)
            return
        if not full:
            self.keys("file (counts-only)", f)
            self.keys("numbered_families", f["numbered_families"])
            self.host(f["numbered_families"]["sizes"])
            self.keys("kinds_found (csv)" if f["kind"] == "csv" else "kinds_found (sav)", f["kinds_found"])
            return
        if f["subset"] is not None:
            self.keys("file subset", f["subset"])
            self.host(f["subset"]["rows_in_subset"])
        if f["kind"] == "csv":
            self.keys("file (csv)", f)
            for v in f["variables"]:
                self.keys("variable (csv)", v)
            c = f["candidates"]
            self.keys("candidates (csv)", c)
            for s in c["numbered_sets_by_name"]:
                self.keys("numbered_set_by_name", s)
                self.host(s["n_members"])
            for s in c["named_like"]:
                self.keys("named_like", s)
            return
        self.keys("file (sav)", f)
        self.host(f["rows_in_file"])
        for v in f["variables"]:
            self.keys("variable (sav)", v)
            self.keys("value_labels", v["value_labels"])
            self.keys("declared_missing", v["declared_missing"])
        c = f["candidates"]
        self.keys("candidates (sav)", c)
        search = c["identifier_search"]
        self.keys("identifier_search", search)
        self.host(search["rows_tested"])
        self.host(search["cells_read"])
        for e in search["single_column"]:
            self.keys("single_column", e)
            for k in ("rows_with_value", "distinct_values", "rows_system_missing"):
                self.host(e[k])
            for m in e["rows_missing_by_code"]:
                self.keys("missing_by_code", m)
                self.host(m["rows"])
            for m in e["rows_missing_by_range"]:
                self.keys("missing_by_range", m)
                self.host(m["rows"])
        self.keys("pair_search", search["pair_search"])
        for e in c["identifiers"]:
            self.keys("identifier", e)
            self.host(e["rows_tested"])
        for e in c["composite_keys"]:
            self.keys("composite_key", e)
            self.host(e["rows_tested"])
        for e in c["weights"]:
            self.keys("weight", e)
        for e in c["weight_derived"]:
            self.keys("weight_derived", e)
        for e in c["replicate_sets"]:
            self.keys("replicate_set", e)
            self.host(e["n_members"])
        for e in c["jackknife_pairs"]:
            self.keys("jackknife_pair", e)
        for e in c["plausible_value_sets"]:
            self.keys("plausible_value_set", e)
            self.host(e["n_members"])
            for left in e["left_out"]:
                self.keys("left_out", left)
        for e in c["other_numbered_sets"]:
            self.keys("other_numbered_set", e)
            self.host(e["n_members"])


def _broken_sav(folder: Path) -> Path:
    path = folder / "broken.sav"
    path.write_bytes(b"not an SPSS file at all\n")
    return path


def test_the_output_follows_the_schema_in_the_docstring(tmp_path):
    """The docstring's schema lines are the output's keys, object by object,
    and every line is used by some output (none is stale)."""
    pdf = tmp_path / "Guide.pdf"
    pdf.write_bytes(b"%PDF-1.4 synthetic\n")
    files = [str(f) for f in (
        timss_like_student(tmp_path), link_file(tmp_path), missing_codes_file(tmp_path),
        school_like(tmp_path), pv_with_left_out(tmp_path), pisa_like_student(tmp_path),
        small_csv(tmp_path), pdf, _broken_sav(tmp_path))]
    check = _SchemaCheck()
    check.output(dr.describe(files))
    check.output(dr.describe(files, subset=("IDCNTRY", "840")))
    check.output(dr.describe(files, subset=("IDCNTRY", "840"), counts_only=True))
    assert set(check.schema) == check.seen, sorted(set(check.schema) - check.seen)


# ---------------------------------------------------------------------------
# No value from a data row; host_only
# ---------------------------------------------------------------------------
def _distinctive(folder: Path) -> tuple[Path, dict]:
    """Every row value is distinctive: no code, count, cap or label equals one."""
    cols = {
        "CNT": ["USA", "USA", "USA", "USA", "QQZ", "QQZ"],
        "IDSCHOOL": [731907.0, 731907.0, 731908.0, 731908.0, 731909.0, 731909.0],
        "IDSTUD": [9182736.0, 9182747.0, 9182758.0, 9182769.0, 9182770.0, 9182781.0],
        "TOTWGT": [37.412983, 38.519274, 39.627165, 40.738456, 41.849347, 42.951238],
        "PV1SCIE": [481.33917, 492.44828, 503.55739, 514.66641, 525.77752, 536.88863],
        "PV2SCIE": [471.23816, 482.34927, 493.45838, 504.56749, 515.67651, 526.78762],
        "HOURSX": [1234.5671, 1345.6782, 1456.7893, 1567.8904, 1678.9015, 1789.0126],
        "NOTE": ["QXJ-81729", "QXJ-81730", "QXJ-81731", "QXJ-81732", "QXJ-81733", "QXJ-81734"],
    }
    labels = {"IDSCHOOL": "School ID", "IDSTUD": "Student ID", "TOTWGT": "TOTAL STUDENT WEIGHT",
              "PV1SCIE": "Plausible Value 1 in Science", "PV2SCIE": "Plausible Value 2 in Science",
              "HOURSX": "Hours", "NOTE": "A note"}
    measure = {"CNT": "nominal", "IDSCHOOL": "nominal", "IDSTUD": "nominal", "TOTWGT": "scale",
               "PV1SCIE": "scale", "PV2SCIE": "scale", "HOURSX": "nominal", "NOTE": "nominal"}
    return _sav(folder / "distinct.sav", cols, labels=labels, measure=measure,
                formats={"IDSCHOOL": "F6.0", "IDSTUD": "F8.0", "HOURSX": "F9.4"},
                missing={"IDSTUD": [99999999.0]}), cols


def _forms(value) -> set[str]:
    if isinstance(value, str):
        return {value}
    f = float(value)
    out = {repr(f), str(f)}
    if f.is_integer():
        out.add(str(int(f)))
    return out


def _text_without_hash(output: dict) -> str:
    clean = json.loads(json.dumps(output))
    clean["reader"]["sha256"] = ""
    return json.dumps(clean, ensure_ascii=False)


def test_no_value_of_a_data_row_is_written(tmp_path):
    path, cols = _distinctive(tmp_path)
    csv_path = small_csv(tmp_path)
    output = dr.describe([str(path), str(csv_path)], subset=("CNT", "USA"))
    text = _text_without_hash(output)
    values = [v for col in cols.values() for v in col if v != "USA"]  # USA is the caller's own value
    values += [84012001, 12.583917, 10.271934, 477.31928, 0.41729, -0.52831, 13.694028, 489.42039]
    for value in values:
        for form in _forms(value):
            pattern = re.escape(form) if isinstance(value, str) else r"(?<![0-9])" + re.escape(form) + r"(?![0-9])"
            assert not re.search(pattern, text), f"a row value reached the output: {form}"
    # The checks above were made on a full output: the identifier tests did read rows.
    record = output["files"][0]
    assert _names(record["candidates"]["identifiers"]) == ["IDSTUD"]
    assert record["candidates"]["identifier_search"]["rows_tested"]["value"] == 4


HOST_KEYS = {"rows_in_file", "rows_in_subset", "rows_tested", "cells_read", "rows_with_value",
             "distinct_values", "rows_system_missing", "rows", "n_members", "sizes"}


def _walk(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path + (k,), k, v
            yield from _walk(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, path + (i,))


def test_set_sizes_row_counts_and_distinct_counts_are_host_only(tmp_path):
    files = [pisa_like_student(tmp_path), timss_like_student(tmp_path), small_csv(tmp_path)]
    for counts_only in (False, True):
        output = dr.describe([str(f) for f in files], subset=("CNT", "USA"), counts_only=counts_only)
        marked = 0
        for path, key, value in _walk(output):
            if key not in HOST_KEYS:
                continue
            if isinstance(value, dict):
                assert value.get("host_only") is True and "value" in value, path
                marked += 1
            else:
                assert value is None or value in (dr.DECLARATIONS_ONLY, "not counted"), (path, value)
        assert marked > 0


# ---------------------------------------------------------------------------
# Rule 28: declared missing codes, read only with user_missing=True
# ---------------------------------------------------------------------------
def test_declared_missing_codes_come_only_with_user_missing(tmp_path, monkeypatch):
    path = missing_codes_file(tmp_path)
    _, default = pyreadstat.read_sav(str(path), metadataonly=True)
    assert default.missing_ranges == {}  # a default read returns none: the trap
    _, flagged = pyreadstat.read_sav(str(path), metadataonly=True, user_missing=True)
    assert set(flagged.missing_ranges) == {"ITEMA", "ITEMB", "STRV"}

    calls = []
    real = pyreadstat.read_sav

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(pyreadstat, "read_sav", spy)
    record = _one(path)
    assert calls and all(c.get("user_missing") is True for c in calls)
    assert all(c.get("output_format") == "dict" for c in calls)
    a = _variable(record, "ITEMA")
    assert a["declared_missing"] == {"values": [97, 98, 99], "ranges": []}
    assert a["value_labels"]["real_codes"] == [[1, "Yes"], [2, "No"]]
    assert a["value_labels"]["missing_codes"] == [[97, "Not applicable"], [98, "Invalid"], [99, "Missing"]]
    assert a["labelled_like_missing_not_declared"] == []
    b = _variable(record, "ITEMB")
    assert b["declared_missing"] == {"values": [9995], "ranges": [[9996, 9999]]}
    assert b["value_labels"] == {"real_codes": [], "missing_codes": [[9995, "Not reached"], [9997, "Omitted"]]}
    s = _variable(record, "STRV")
    assert s["type"] == "string" and s["declared_missing"] == {"values": ["ZZZ"], "ranges": []}


def test_codes_labelled_like_missing_but_not_declared_are_listed_and_count_as_real(tmp_path):
    record = _one(missing_codes_file(tmp_path))
    c = _variable(record, "ITEMC")
    assert c["declared_missing"] == {"values": [], "ranges": []}
    assert c["value_labels"]["missing_codes"] == []
    assert c["labelled_like_missing_not_declared"] == [[97, "Not Applicable"], [98, "Invalid"], [99, "Missing"]]
    d = _variable(record, "ITEMD")  # a real code whose label holds "missing": listed, a report-only hit
    assert [code for code, _ in d["labelled_like_missing_not_declared"]] == [0, 1]
    cands = _names(record["candidates"]["identifier_search"]["single_column"])
    assert "ITEMC" not in cands and "ITEMD" not in cands and "ITEMA" not in cands
    assert "ITEMB" in cands  # value labels on missing codes only: a candidate
    entry = _single(record, "ITEMB")
    # Its declared codes sit on two rows: distinct where present, no identifier (must 1).
    assert entry["outcome"] == "unique where present"
    assert entry["coverage"] == "no value on some rows tested"
    assert record["candidates"]["identifiers"] == []
    assert [m["code"] for m in entry["rows_missing_by_code"]] == [9995]
    assert entry["rows_missing_by_code"][0]["rows"]["value"] == 1
    assert entry["rows_missing_by_range"] == [{"range": [9996, 9999], "rows": {"host_only": True, "value": 1}}]
    assert "STRV" not in cands  # a string is never a candidate


# ---------------------------------------------------------------------------
# S1: numbered families
# ---------------------------------------------------------------------------
def test_a_numbered_family_is_named_by_its_last_run_of_digits_wherever_it_sits():
    names = ([f"PV{k}MATH" for k in range(1, 11)] + [f"BSMMAT0{k}" for k in range(1, 6)]
             + [f"W_FSTURWT{k}" for k in range(1, 81)] + ["ST001D01T", "IDSTUD", "CNT"]
             + [f"ST250Q0{k}JA" for k in range(1, 6)])
    fams = {f["pattern"]: f for f in dr.numbered_families(names)}
    assert set(fams) == {"PV{n}MATH", "BSMMAT{n}", "W_FSTURWT{n}", "ST250Q{n}JA"}
    assert fams["PV{n}MATH"]["members"] == [f"PV{k}MATH" for k in range(1, 11)]
    assert fams["BSMMAT{n}"]["padded"] is True and fams["PV{n}MATH"]["padded"] is False
    assert len(fams["W_FSTURWT{n}"]["members"]) == 80


def test_unpadded_replicates_beside_padded_ones_are_two_families():
    names = [f"RWT{k}" for k in range(1, 81)] + [f"RWT{k:03d}" for k in range(1, 201)]
    fams = dr.numbered_families(names)
    assert [(f["pattern"], len(f["members"]), f["padded"]) for f in fams] == [
        ("RWT{n}", 200, True), ("RWT{n}", 80, False)]
    assert fams[0]["members"][0] == "RWT001" and fams[0]["members"][-1] == "RWT200"
    assert fams[1]["members"][-1] == "RWT80"


def test_unpadded_and_padded_replicate_sets_in_one_file(tmp_path):
    n = 4
    cols, labels, measure = {}, {}, {}
    for k in range(1, 81):
        cols[f"W_FSTURWT{k}"] = [1.0 + k + i for i in range(n)]
        labels[f"W_FSTURWT{k}"] = f"FINAL STUDENT REPLICATE BRR-FAY WEIGHT{k}"
    for k in range(1, 201):
        cols[f"RWGT{k:03d}"] = [2.0 + k + i for i in range(n)]
        labels[f"RWGT{k:03d}"] = f"BOOTSTRAP REPLICATE WEIGHT {k:03d}"
    for k in range(1, 81):
        cols[f"RWT{k}"] = [3.0 + k + i for i in range(n)]
        labels[f"RWT{k}"] = f"REPLICATE WEIGHT {k}"
    for k in range(1, 201):
        cols[f"RWT{k:03d}"] = [4.0 + k + i for i in range(n)]
        labels[f"RWT{k:03d}"] = f"REPLICATE WEIGHT {k}"
    measure = {c: "scale" for c in cols}
    record = _one(_sav(tmp_path / "reps.sav", cols, labels=labels, measure=measure))
    sets = [(s["pattern"], len(s["members"]), s["members"][0], s["members"][-1])
            for s in record["candidates"]["replicate_sets"]]
    assert sets == [
        ("W_FSTURWT{n}", 80, "W_FSTURWT1", "W_FSTURWT80"),
        ("RWGT{n}", 200, "RWGT001", "RWGT200"),
        ("RWT{n}", 80, "RWT1", "RWT80"),
        ("RWT{n}", 200, "RWT001", "RWT200"),
    ]
    assert record["candidates"]["weights"] == []


# ---------------------------------------------------------------------------
# Rule 29: plausible values
# ---------------------------------------------------------------------------
def test_plausible_values_by_measure_and_labels_not_benchmark_flags(tmp_path):
    record = _one(timss_like_student(tmp_path))
    c = record["candidates"]
    pv = _set_by_pattern(c["plausible_value_sets"], "BSMMAT{n}")
    assert pv["members"] == [f"BSMMAT0{k}" for k in range(1, 6)]
    assert pv["n_members"] == {"host_only": True, "value": 5}
    assert pv["left_out"] == []
    assert [s["pattern"] for s in c["plausible_value_sets"]] == ["BSMMAT{n}"]
    flags = _set_by_pattern(c["other_numbered_sets"], "BSMIBM{n}")  # never a member
    assert flags["members"] == [f"BSMIBM0{k}" for k in range(1, 6)]


def test_an_index_inside_the_name_makes_one_set(tmp_path):
    record = _one(pisa_like_student(tmp_path))
    pv = _set_by_pattern(record["candidates"]["plausible_value_sets"], "PV{n}MATH")
    assert pv["members"] == [f"PV{k}MATH" for k in range(1, 11)]
    battery = _set_by_pattern(record["candidates"]["other_numbered_sets"], "ST250Q{n}JA")
    assert len(battery["members"]) == 5  # a numbered questionnaire battery: no set of either kind


def pv_with_left_out(folder: Path) -> Path:
    """A plausible-value family with one member declared nominal."""
    n = 4
    cols = {f"PV{k}READ": [300.5 + k + i for i in range(n)] for k in range(1, 4)}
    labels = {f"PV{k}READ": f"Plausible Value {k} in Reading" for k in range(1, 4)}
    measure = {"PV1READ": "scale", "PV2READ": "scale", "PV3READ": "nominal"}
    return _sav(folder / "pv.sav", cols, labels=labels, measure=measure)


def test_a_member_that_fails_the_rule_is_left_out_with_its_reason(tmp_path):
    record = _one(pv_with_left_out(tmp_path))
    pv = record["candidates"]["plausible_value_sets"][0]
    assert pv["members"] == ["PV1READ", "PV2READ"]
    assert pv["left_out"] == [{"name": "PV3READ", "why": "measure nominal, not scale"}]


# ---------------------------------------------------------------------------
# Rule 30: weights, weight-derived, replicate sets, jackknife pairs
# ---------------------------------------------------------------------------
def test_weights_by_measure_labels_and_whole_words(tmp_path):
    p = _one(pisa_like_student(tmp_path))
    assert _names(p["candidates"]["weights"]) == ["W_FSTUWT"]
    rep = _set_by_pattern(p["candidates"]["replicate_sets"], "W_FSTURWT{n}")
    assert len(rep["members"]) == 80 and rep["n_members"]["value"] == 80
    names = _names(p["candidates"]["weights"])
    assert "WB151Q01HA" not in names  # the body-weight item: nominal
    assert "GROSAGR" not in names  # "Growth": WT inside a word is no word
    t = _one(timss_like_student(tmp_path))
    tw = _names(t["candidates"]["weights"])
    assert tw == ["TOTWGT", "HOUWGT", "SENWGT", "WGTFAC1", "WGTFAC2", "WGTFAC3",
                  "WGTADJ1", "WGTADJ2", "WGTADJ3"]
    assert "MS52011" not in tw  # a test item about weight: nominal, labelled codes
    assert "IDUNIT" not in tw  # a unit number with WGT in its label: nominal
    # Pinned as M2's word rule reads, a misfire of that rule: "UNIT NUMBER FOR
    # WGT ADJUSTMENT" holds NUMBER beside WGT, so it is reported weight-derived
    # (not a weight either way). The listing's comparer counts such cases.
    assert _names(t["candidates"]["weight_derived"]) == ["IDUNIT"]


def test_a_weight_family_whose_labels_differ_is_no_replicate_set(tmp_path):
    t = _one(timss_like_student(tmp_path))
    assert t["candidates"]["replicate_sets"] == []
    by_name = {w["name"]: w for w in t["candidates"]["weights"]}
    assert by_name["WGTFAC2"]["in_numbered_family"] == "WGTFAC{n}"
    assert by_name["WGTFAC2"]["why_not_in_a_replicate_set"].startswith("its label differs")
    assert by_name["TOTWGT"]["in_numbered_family"] is None
    assert by_name["TOTWGT"]["why_not_in_a_replicate_set"] is None


def test_sums_and_counts_of_weights_are_weight_derived(tmp_path):
    s = _one(school_like(tmp_path))
    c = s["candidates"]
    assert _names(c["weights"]) == ["SCHWGT"]
    assert _names(c["weight_derived"]) == ["STOTWGTU", "NSTUWGT", "WGTTOT"]
    assert [d["measure"] for d in c["weight_derived"]] == ["scale", "nominal", "scale"]
    # Pinned as the rule reads: "Sum of W_FSTUWT" names a weight variable, not a
    # weight word, so it is neither a weight nor weight-derived.
    assert "W_FSTUWT_SCH_SUM" not in _names(c["weights"]) + _names(c["weight_derived"])
    # "N of W_FSTUWT": N is not one of the words; nominal, so an identifier candidate.
    assert "W_FSTUWT_SCH_N" in _names(c["identifier_search"]["single_column"])
    # "TOTAL STUDENT WEIGHT" says TOTAL, not TOTAL OF: a weight.
    t = _one(timss_like_student(tmp_path))
    assert "TOTWGT" in _names(t["candidates"]["weights"])


def test_a_scale_body_weight_variable_is_read_as_a_weight(tmp_path):
    """A known limit, pinned: the label word rule cannot tell a body weight
    declared scale from a survey weight; only the measure stops the PISA-like item."""
    cols = {"BODYW": [61.5, 72.25, 58.75]}
    record = _one(_sav(tmp_path / "body.sav", cols, labels={"BODYW": "Body weight (kg)"},
                       measure={"BODYW": "scale"}))
    assert _names(record["candidates"]["weights"]) == ["BODYW"]


def test_a_zone_and_a_replicate_code_make_a_jackknife_pair(tmp_path):
    t = _one(timss_like_student(tmp_path))
    pairs = t["candidates"]["jackknife_pairs"]
    assert [(p["zone"], p["replicate_code"], p["pairing"]) for p in pairs] == [
        ("JKZONE", "JKREP", "the file's one zone and one replicate code")]


def test_two_zones_and_two_codes_pair_by_their_labels(tmp_path):
    n = 4
    cols = {"JKZONE": [1.0, 2.0, 1.0, 2.0], "JKREP": [0.0, 1.0, 1.0, 0.0],
            "JKCZONE": [1.0, 1.0, 2.0, 2.0], "JKCREP": [1.0, 0.0, 0.0, 1.0]}
    labels = {"JKZONE": "JACKKNIFE ZONE", "JKREP": "JACKKNIFE REPLICATE CODE",
              "JKCZONE": "CLASS JACKKNIFE ZONE", "JKCREP": "CLASS JACKKNIFE REPLICATE CODE"}
    record = _one(_sav(tmp_path / "jk.sav", cols, labels=labels,
                       measure={c: "nominal" for c in cols}))
    pairs = [(p["zone"], p["replicate_code"]) for p in record["candidates"]["jackknife_pairs"]]
    assert pairs == [("JKZONE", "JKREP"), ("JKCZONE", "JKCREP")]
    labels["JKCZONE"] = "JACKKNIFE ZONE"
    labels["JKCREP"] = "JACKKNIFE REPLICATE CODE"
    record = _one(_sav(tmp_path / "jk2.sav", cols, labels=labels,
                       measure={c: "nominal" for c in cols}))
    pairings = [p["pairing"] for p in record["candidates"]["jackknife_pairs"]]
    assert len(pairings) == 4 and all("ambiguous" in p for p in pairings)


# ---------------------------------------------------------------------------
# Rule 31: identifiers, composite keys, the caps
# ---------------------------------------------------------------------------
def test_identifier_candidates_and_the_single_column_test(tmp_path):
    t = _one(timss_like_student(tmp_path))
    search = t["candidates"]["identifier_search"]
    assert _names(search["single_column"]) == ["IDSCHOOL", "IDCLASS", "IDSTUD", "IDUNIT", "JKZONE", "JKREP"]
    assert "IDCNTRY" not in _names(search["single_column"])  # a labelled grouping code
    assert _names(t["candidates"]["identifiers"]) == ["IDSTUD"]
    entry = _single(t, "IDSTUD")  # its declared missing code on no row
    assert entry["outcome"] == "unique" and entry["coverage"] == "a value on every row tested"
    assert entry["rows_missing_by_code"] == [{"code": 99999999, "rows": {"host_only": True, "value": 0}}]
    assert entry["rows_with_value"]["value"] == 10 and entry["distinct_values"]["value"] == 10
    assert search["pair_search"]["made"] is False
    assert t["candidates"]["composite_keys"] == []


def test_a_link_file_is_keyed_by_a_pair(tmp_path):
    record = _one(link_file(tmp_path))
    c = record["candidates"]
    assert c["identifiers"] == []
    assert [k["names"] for k in c["composite_keys"]] == [["IDSTUD", "IDTEACH"]]
    assert c["composite_keys"][0]["rows_tested"] == {"host_only": True, "value": 6}
    assert c["identifier_search"]["pair_search"]["made"] is True
    # No candidate of the file is "unique where present": the key has no caution.
    assert c["composite_keys"][0]["caution"] is None


def test_an_identifier_unique_only_within_a_parent_is_the_pair_test(tmp_path):
    record = _one(within_parent_file(tmp_path))
    assert record["candidates"]["identifiers"] == []
    assert [k["names"] for k in record["candidates"]["composite_keys"]] == [["IDSCHOOL", "STUDNUM"]]
    assert record["candidates"]["composite_keys"][0]["caution"] is None


def sparse_beside_a_pair(folder: Path, missing: str) -> Path:
    """Must 1 of the diff review: 1,000 rows; IDA and IDB key the file as a
    pair; SPARSEID has two distinct values and, on the other 998 rows, no
    value (system-missing, or a declared missing code)."""
    n = 1000
    cols = {"IDA": [float(1001 + i // 4) for i in range(n)],
            "IDB": [float(1 + i % 4) for i in range(n)],
            "SPARSEID": [7301.0, 7302.0] + ([None] if missing == "system" else [9999.0]) * (n - 2),
            "SCORE": [500.5 + i for i in range(n)]}
    measure = {"IDA": "nominal", "IDB": "nominal", "SPARSEID": "nominal", "SCORE": "scale"}
    formats = {"IDA": "F4.0", "IDB": "F1.0", "SPARSEID": "F4.0"}
    declared = {"SPARSEID": [9999.0]} if missing == "declared" else None
    return _sav(folder / f"sparse_{missing}.sav", cols, measure=measure, formats=formats,
                missing=declared)


@pytest.mark.parametrize("missing", ["system", "declared"])
def test_a_sparse_unique_column_is_no_identifier_and_the_pair_is_found(tmp_path, missing):
    record = _one(sparse_beside_a_pair(tmp_path, missing))
    c = record["candidates"]
    entry = _single(record, "SPARSEID")
    assert entry["outcome"] == "unique where present"
    assert entry["coverage"] == "no value on some rows tested"
    assert entry["rows_with_value"]["value"] == 2
    if missing == "system":
        assert entry["rows_system_missing"]["value"] == 998
    else:
        assert entry["rows_missing_by_code"] == [{"code": 9999, "rows": {"host_only": True, "value": 998}}]
    assert c["identifiers"] == []
    pair = c["identifier_search"]["pair_search"]
    assert pair["made"] is True and pair["candidates_taken"] == ["IDA", "IDB"]
    assert [k["names"] for k in c["composite_keys"]] == [["IDA", "IDB"]]
    assert c["composite_keys"][0]["rows_tested"] == {"host_only": True, "value": 1000}
    assert _single(record, "IDA")["coverage"] == "a value on every row tested"
    # The true key is found while SPARSEID is "unique where present", so it
    # carries the caution too: the reader cannot tell it from a chance key.
    caution = c["composite_keys"][0]["caution"]
    assert caution.startswith("found while SPARSEID is unique where present")
    assert caution.endswith("on a small file a pair can be unique by chance")


def test_a_pair_present_on_some_rows_only_is_no_key(tmp_path):
    """Must 1: a pair key needs both columns present on every row tested. XA
    and XB each repeat a value; where both have one (6 of 24 rows) the pairs
    are distinct, which made a "composite key" on 9dbfa8b.

    This fixture repeats ICCS's NCQ case (the held-back run's national-context
    file, as `reviews/n30/b53/comparison_iccs.md` describes it: 24 rows, 12
    and 11 values, 6 rows where both have one); its shape was taken from that
    report after the ICCS run had been scored. No rule was fitted to it: must
    1 came from the diff reviewer's synthetic probe, written before the ICCS
    run ended."""
    none = [None] * 24
    xa = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0] + none[:12]
    xb = none[:6] + [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0] + none[:7]
    record = _one(_sav(tmp_path / "sparsepair.sav", {"XA": xa, "XB": xb},
                       measure={"XA": "nominal", "XB": "nominal"}, formats={"XA": "F2.0", "XB": "F2.0"}))
    c = record["candidates"]
    assert [(_single(record, n)["outcome"], _single(record, n)["coverage"]) for n in ("XA", "XB")] == [
        ("not unique", "no value on some rows tested")] * 2
    assert c["composite_keys"] == [] and c["identifiers"] == []
    assert c["identifier_search"]["pair_search"]["made"] is False


def test_the_pair_test_needs_both_columns_on_every_row():
    from array import array
    a, b = array("d", [1.0, 2.0, 3.0]), array("d", [1.0, 1.0, 1.0])
    full = bytearray([1, 1, 1])
    assert dr._pair_test(a, full, b, full) == (3, True)
    for gap in (bytearray([0, 1, 1]), bytearray([1, 0, 1]), bytearray([1, 1, 0])):  # first, middle, last row
        assert dr._pair_test(a, gap, b, full)[1] is False, gap
        assert dr._pair_test(a, full, b, gap)[1] is False, gap


def identifier_with_its_code_on_two_rows(folder: Path) -> Path:
    """The look's S7 trap, back (the diff review's second look, must 1): 10
    rows; IDSTUD is the true identifier, its declared missing code 99999999
    on 2 rows, beside small-range codes (school, class, unit, zone, replicate)
    that can pair by chance. The shape of the reviewer's probe3.py case 1 and
    probe4.py (TIMSS-like names)."""
    n = 10
    ids = [7301001.0 + i for i in range(n - 2)] + [99999999.0, 99999999.0]
    cols = {"IDSCHOOL": [5001.0 + (i // 5) for i in range(n)],
            "IDCLASS": [500101.0 + (i // 5) for i in range(n)],
            "IDSTUD": ids,
            "IDUNIT": [float(1 + i % 3) for i in range(n)],
            "JKZONE": [float(1 + i % 4) for i in range(n)],
            "JKREP": [float(i % 2) for i in range(n)]}
    labels = {"IDSCHOOL": "*SCHOOL ID*", "IDCLASS": "*CLASS ID*", "IDSTUD": "*STUDENT ID*",
              "IDUNIT": "UNIT NUMBER FOR WGT ADJUSTMENT", "JKZONE": "JACKKNIFE ZONE",
              "JKREP": "JACKKNIFE REPLICATE CODE"}
    formats = {"IDSCHOOL": "F4.0", "IDCLASS": "F6.0", "IDSTUD": "F8.0", "IDUNIT": "F3.0",
               "JKZONE": "F2.0", "JKREP": "F1.0"}
    return _sav(folder / "codeontworows.sav", cols, labels=labels,
                measure={c: "nominal" for c in cols}, formats=formats,
                value_labels={"IDSTUD": {99999999.0: "Omitted or invalid"}},
                missing={"IDSTUD": [99999999.0]})


def test_an_identifier_with_its_code_on_two_rows_is_a_known_misfire(tmp_path):
    """A known misfire, pinned as the rule gives it (the second look's must
    1): the true identifier IDSTUD has a gap (its declared code on 2 of 10
    rows), so it is "unique where present", no identifier; the pair search
    then reports keys unique only by chance, on the whole file a unit number
    with a jackknife zone, on the 5-row subset IDSCHOOL=5002 two of them.
    Each such key's caution names IDSTUD (should 1, first form)."""
    path = identifier_with_its_code_on_two_rows(tmp_path)
    for subset, keys in ((None, [["IDUNIT", "JKZONE"]]),
                         (("IDSCHOOL", "5002"), [["IDUNIT", "JKZONE"], ["IDUNIT", "JKREP"]])):
        record = _one(path, subset=subset)
        c = record["candidates"]
        entry = _single(record, "IDSTUD")
        assert (entry["outcome"], entry["coverage"]) == ("unique where present", "no value on some rows tested")
        assert entry["rows_missing_by_code"] == [{"code": 99999999, "rows": {"host_only": True, "value": 2}}]
        assert c["identifiers"] == []
        assert [k["names"] for k in c["composite_keys"]] == keys
        for key in c["composite_keys"]:
            assert key["caution"] == ("found while IDSTUD is unique where present (no value on some "
                                      "rows tested, so no identifier): on a small file a pair can be "
                                      "unique by chance")
        if subset:
            assert record["subset"]["rows_in_subset"]["value"] == 5


def test_the_limits_say_an_identifier_with_a_gap_is_unique_where_present(tmp_path):
    """The second look's must 1: the limits say that an identifier with any gap
    is "unique where present" (its declared codes still left out of the test)
    and that the pair search may then report a key unique only by chance on a
    small file."""
    line = [text for text in dr._limits() if text.startswith("Identifiers:")]
    assert len(line) == 1
    assert "an identifier with any gap" in line[0]
    assert "its declared codes still left out of the test" in line[0]
    assert "a key that is unique only by chance on a small file" in line[0]


@pytest.mark.parametrize("names, words", [
    (["SPARSEA", "SPARSEB"], "SPARSEA and SPARSEB are"),
    (["SPARSEA", "SPARSEB", "SPARSEC"], "SPARSEA, SPARSEB and SPARSEC are"),
])
def test_the_caution_names_several_candidates(tmp_path, names, words):
    """Could 4 of the third look: with more than one candidate "unique where
    present", the caution joins their names and says "are"."""
    n = 12
    cols = {"IDA": [float(1001 + i // 4) for i in range(n)], "IDB": [float(1 + i % 4) for i in range(n)]}
    for k, name in enumerate(names):
        cols[name] = [7301.0 + 100 * k, 7302.0 + 100 * k] + [None] * (n - 2)
    record = _one(_sav(tmp_path / "sparse_several.sav", cols, measure={c: "nominal" for c in cols}))
    keys = record["candidates"]["composite_keys"]
    assert [k["names"] for k in keys] == [["IDA", "IDB"]]
    assert keys[0]["caution"] == (f"found while {words} unique where present (no value on some rows "
                                  "tested, so no identifier): on a small file a pair can be unique by chance")


def test_the_limits_say_any_small_file_key_can_be_unique_by_chance():
    """Could 3 of the third look: the limits say that any pair key found on a
    small file can be unique by chance, whether or not a candidate is "unique
    where present"; the caution marks only the case with such a candidate."""
    line = [text for text in dr._limits() if text.startswith("Identifiers:")]
    assert len(line) == 1
    assert ("any pair key found on a small file can be unique by chance, whether or not a "
            "candidate is 'unique where present'") in line[0]
    assert "caution marks only the case with such a candidate" in line[0]


def test_continuous_variables_declared_nominal(tmp_path):
    record = _one(school_like(tmp_path))
    assert _single(record, "BCBGHRSX")["outcome"] == "not whole numbers"
    # A known limit, pinned: whole-number values unique by chance make an
    # identifier; its print format (decimals) is shown beside it.
    hours = _single(record, "BCDGTIHY")
    assert hours["outcome"] == "unique" and hours["whole_number_format"] is False
    assert _names(record["candidates"]["identifiers"]) == ["IDSCHOOL", "BCDGTIHY"]
    p = _one(pisa_like_student(tmp_path), subset=("CNT", "USA"))
    assert _single(p, "WB151Q01HA")["outcome"] == "not whole numbers"


def test_a_string_identifier_is_not_searched(tmp_path):
    cols = {"STUKEY": ["K-1", "K-2", "K-3", "K-4"], "SCORE": [1.5, 2.5, 3.5, 4.5]}
    record = _one(_sav(tmp_path / "strid.sav", cols, measure={"STUKEY": "nominal", "SCORE": "scale"}))
    search = record["candidates"]["identifier_search"]
    assert search["candidates"] == 0 and record["candidates"]["identifiers"] == []
    assert search["rows_rule"] == "no identifier candidate: no row read"
    assert any("string identifier is not searched" in line for line in dr.describe(
        [str(tmp_path / "strid.sav")])["limits"])


def test_a_measure_unknown_is_no_claim(tmp_path):
    n = 4
    cols = {"IDSTUD": [7301001.0 + i for i in range(n)], "TOTWGT": [1.5 + i for i in range(n)],
            "PV1MATH": [400.5 + i for i in range(n)], "PV2MATH": [401.5 + i for i in range(n)]}
    labels = {"IDSTUD": "STUDENT ID", "TOTWGT": "TOTAL STUDENT WEIGHT",
              "PV1MATH": "Plausible Value 1 in Mathematics", "PV2MATH": "Plausible Value 2 in Mathematics"}
    record = _one(_sav(tmp_path / "unknown.zsav", cols, labels=labels, compress=True))
    assert {v["measure"] for v in record["variables"]} == {"unknown"}
    c = record["candidates"]
    assert c["identifiers"] == [] and c["weights"] == [] and c["plausible_value_sets"] == []
    assert c["identifier_search"]["candidates"] == 0
    assert _set_by_pattern(c["other_numbered_sets"], "PV{n}MATH")["members"] == ["PV1MATH", "PV2MATH"]


def test_the_limits_say_what_an_unknown_or_ordinal_variable_can_still_be(tmp_path):
    """Must 2 of the diff review: the limits line on measures says what the
    code does. An ordinal sum of weights is weight-derived and ordinal ORD1
    and ORD2 make a numbered set, as the line now says."""
    cols = {"STOTWGTU": [180.5, 181.5, 182.5], "ORD1": [1.0, 2.0, 3.0], "ORD2": [2.0, 3.0, 1.0]}
    path = _sav(tmp_path / "ordinal.sav", cols, labels={"STOTWGTU": "SUM OF STUDENT WEIGHTS"},
                measure={c: "ordinal" for c in cols})
    output = dr.describe([str(path)])
    c = output["files"][0]["candidates"]
    assert _names(c["weight_derived"]) == ["STOTWGTU"]
    assert _set_by_pattern(c["other_numbered_sets"], "ORD{n}")["members"] == ["ORD1", "ORD2"]
    line = [text for text in output["limits"] if text.startswith("Measures are taken as declared")]
    assert len(line) == 1
    assert "can still be reported weight-derived" in line[0]
    assert "a member of an other numbered set" in line[0]
    assert "no candidate of any kind" not in line[0]


def test_the_wordings_the_diff_review_named():
    """Could 1: the file is never kept whole (with a subset every row is
    parsed for its column); the caps line names the file's first rows when
    there is no subset; a number repeats within a family only where a name
    repeats."""
    doc = " ".join((dr.__doc__ or "").split())
    assert "never kept whole" in doc and "never read whole" not in doc
    assert "a number repeats within a family only where a name repeats" in doc
    caps = [text for text in dr._limits() if text.startswith("Caps:")]
    assert len(caps) == 1 and "the file's when there is no subset" in caps[0]


def test_more_candidates_than_the_pair_cap(tmp_path):
    rows = [float(r // 2 + 1) for r in range(8)]  # each row twice: no pair can be unique
    cols, formats = {}, {}
    for k in range(1, 4):
        cols[f"DECX{k}"] = [x + k for x in rows]
        formats[f"DECX{k}"] = "F8.2"  # whole values, a format with decimals
    for k in range(1, 31):
        cols[f"CODEX{k:02d}"] = [x * k for x in rows]
        formats[f"CODEX{k:02d}"] = "F4.0"
    record = _one(_sav(tmp_path / "many.sav", cols, measure={c: "nominal" for c in cols},
                       formats=formats))
    search = record["candidates"]["identifier_search"]
    assert search["candidates"] == 33
    pair = search["pair_search"]
    assert pair["made"] is True
    assert pair["candidates_taken"] == [f"CODEX{k:02d}" for k in range(1, 31)]  # whole formats first
    assert pair["candidates_past_cap"] == ["DECX1", "DECX2", "DECX3"]
    assert pair["pairs_tested"] == 435
    assert record["candidates"]["composite_keys"] == []


def test_the_cell_cap_takes_the_first_rows_and_says_so(tmp_path, monkeypatch):
    n = 25
    cols = {"IDA": [9001.0 + i for i in range(n)], "IDB": [float(i % 7) for i in range(n)],
            "IDC": [float(i % 5) for i in range(n)],
            "CNT": ["USA" if i % 2 == 0 else "QQZ" for i in range(n)]}
    path = _sav(tmp_path / "cap.sav", cols, measure={c: "nominal" for c in cols})
    monkeypatch.setattr(dr, "CELL_CAP", 30)  # 3 candidates: 10 rows
    record = _one(path)
    search = record["candidates"]["identifier_search"]
    assert search["rows_tested"]["value"] == 10 and search["cells_read"]["value"] == 30
    assert search["rows_rule"] == "the file's first rows, up to the cap of 30 cells read"
    assert _names(record["candidates"]["identifiers"]) == ["IDA"]
    subset = _one(path, subset=("CNT", "USA"))
    s = subset["candidates"]["identifier_search"]
    assert subset["subset"]["rows_in_subset"]["value"] == 13
    assert s["rows_tested"]["value"] == 5  # the subset's rows among the 10 read from its first row
    assert s["rows_rule"].startswith("the subset's first rows, up to the cap of 30 cells read")
    monkeypatch.setattr(dr, "CELL_CAP", 5_000_000)
    whole = _one(path, subset=("CNT", "USA"))["candidates"]["identifier_search"]
    assert whole["rows_tested"]["value"] == 13 and whole["rows_rule"] == "every row of the subset"


def test_small_chunks_give_the_same_answer(tmp_path, monkeypatch):
    path = timss_like_student(tmp_path)
    first = _one(path, subset=("IDSCHOOL", "5002"))
    calls = []
    real = pyreadstat.read_sav

    def spy(*args, **kwargs):
        calls.append(kwargs.get("row_limit"))
        return real(*args, **kwargs)

    monkeypatch.setattr(pyreadstat, "read_sav", spy)
    monkeypatch.setattr(dr, "CHUNK_CELLS", 7)
    second = _one(path, subset=("IDSCHOOL", "5002"))
    assert len(calls) > 4  # the rows came in several calls
    first.pop("variables"), second.pop("variables")
    assert first == second


# ---------------------------------------------------------------------------
# The subset
# ---------------------------------------------------------------------------
def test_an_empty_or_one_row_subset_is_not_tested(tmp_path):
    path = pisa_like_student(tmp_path)
    for value, rows in (("ZZZ", 0), ("QQZ", OTHER)):
        record = _one(path, subset=("CNT", value))
        assert record["subset"]["rows_in_subset"]["value"] == rows
    empty = _one(path, subset=("CNT", "ZZZ"))
    search = empty["candidates"]["identifier_search"]
    assert empty["candidates"]["identifiers"] == [] and empty["candidates"]["composite_keys"] == []
    assert {e["outcome"] for e in search["single_column"]} == {"not tested"}
    assert search["rows_rule"].startswith("not tested: fewer than two rows")
    one_row = tmp_path / "one"
    one_row.mkdir()
    cols = {"CNT": ["USA", "QQZ", "QQZ"], "IDSTUD": [7301001.0, 7301002.0, 7301003.0]}
    p = _sav(one_row / "one.sav", cols, measure={"CNT": "nominal", "IDSTUD": "nominal"})
    record = _one(p, subset=("CNT", "USA"))
    assert record["candidates"]["identifiers"] == []
    assert _single(record, "IDSTUD")["outcome"] == "not tested"


def test_the_subset_value_is_read_as_the_columns_type(tmp_path):
    cols = {"CNTRYID": [840.0, 840.0, 840.0, 250.0], "CNT": ["USA", "USA", "USA", "QQZ"],
            "IDSTUD": [7301001.0, 7301002.0, 7301003.0, 7301004.0]}
    path = _sav(tmp_path / "typed.sav", cols, measure={c: "nominal" for c in cols},
                value_labels={"CNTRYID": {840.0: "United States", 250.0: "France"}})
    numeric = _one(path, subset=("CNTRYID", "840"))
    assert numeric["subset"]["status"] == "applied" and numeric["subset"]["rows_in_subset"]["value"] == 3
    assert _names(numeric["candidates"]["identifiers"]) == ["IDSTUD"]
    word = _one(path, subset=("CNTRYID", "USA"))
    assert word["subset"]["status"].startswith("the value is not a number")
    assert word["subset"]["rows_in_subset"]["value"] == 0
    assert word["candidates"]["identifiers"] == []
    padded = _one(path, subset=("CNT", "USA "))
    assert padded["subset"]["rows_in_subset"]["value"] == 3


def test_a_file_without_the_subsets_column_is_reported(tmp_path):
    output = dr.describe([str(pisa_like_student(tmp_path)), str(link_file(tmp_path))],
                         subset=("CNT", "USA"))
    first, second = output["files"]
    assert first["subset"]["status"] == "applied"
    assert second["subset"] == {"column": "CNT", "value": "USA",
                                "status": "the column is not in this file: no row check is made",
                                "rows_in_subset": None}
    search = second["candidates"]["identifier_search"]
    assert search["rows_rule"] == "not tested: the subset's column is not in this file"
    assert second["candidates"]["composite_keys"] == [] and second["candidates"]["identifiers"] == []
    assert first["rows_in_file"]["value"] == US + OTHER


# ---------------------------------------------------------------------------
# The CSV case, the kinds that are only listed, ZSAV
# ---------------------------------------------------------------------------
def test_a_csv_is_read_by_its_header_only(tmp_path):
    record = _one(small_csv(tmp_path))
    assert record["kind"] == "csv" and record["rows_in_file"] == "not counted"
    assert record["encoding"] == "utf-8" and record["delimiter"] == ","
    assert {v["label"] for v in record["variables"]} == {"not declared"}
    assert {v["measure"] for v in record["variables"]} == {"not declared"}
    c = record["candidates"]
    assert c["identifiers"] == "not established"
    assert [s["pattern"] for s in c["numbered_sets_by_name"]] == ["W_FSTURWT{n}", "PV{n}MATH", "ST250Q{n}JA"]
    like = {e["kind"]: e for e in c["named_like"]}
    assert like["weight"]["names"] == ["W_FSTUWT", "W_FSTURWT1", "W_FSTURWT2"]
    assert like["identifier"]["names"] == ["CNTSTUID"]
    assert like["plausible_value"]["names"] == ["PV1MATH", "PV2MATH"]
    assert {e["status"] for e in c["named_like"]} == {"not established"}
    assert like["weight"]["pattern"] == dr.NAMED_LIKE_PATTERNS["weight"]


def test_a_csv_in_latin1_with_semicolons_and_one_with_a_bom(tmp_path):
    latin = tmp_path / "latin.csv"
    latin.write_bytes("ÉCOLEID;POIDSWT;REMARQUE\n7301;1,5;é\n".encode("latin-1"))
    record = _one(latin)
    assert record["encoding"] == "latin-1" and record["delimiter"] == ";"
    assert _names(record["variables"]) == ["ÉCOLEID", "POIDSWT", "REMARQUE"]
    bom = tmp_path / "bom.csv"
    bom.write_bytes(b"\xef\xbb\xbfIDSTUD,TOTWGT\n1,2\n")
    record = _one(bom)
    assert record["encoding"] == "utf-8" and _names(record["variables"]) == ["IDSTUD", "TOTWGT"]


def test_other_kinds_are_listed_by_kind_size_and_name(tmp_path):
    files = {}
    for name, data in [("Guide.pdf", b"%PDF-1.4\n"), ("Codebook.xlsx", b"PK\x03\x04x"),
                       ("BUNDLE.zip", b"PK\x03\x04y"), ("part.z01", b"z"), ("data.dta", b"d"),
                       ("prog.sps", b"DATA LIST.\n"), ("fixed.dat", b"0101\n"), ("notes.txt", b"t")]:
        path = tmp_path / name
        path.write_bytes(data)
        files[name] = path
    por = tmp_path / "port.por"
    pyreadstat.write_por(pd.DataFrame({"A": [1.0, 2.0]}), str(por))
    files["port.por"] = por
    output = dr.describe([str(p) for p in files.values()])
    by_kind = {f["kind"]: f for f in output["files"]}
    assert set(by_kind) == {"pdf", "xlsx", "zip", "z01", "dta", "sps", "dat", "txt", "por"}
    for f in output["files"]:
        assert f["read"] is False and f["bytes"] == Path(f["path"]).stat().st_size
    assert by_kind["zip"]["why_not_read"] == "an archive: never opened"
    assert by_kind["z01"]["why_not_read"] == "an archive: never opened"
    assert by_kind["por"]["why_not_read"].startswith("a kind this reader does not read")


def test_a_zsav_is_read_like_a_sav(tmp_path):
    path = timss_like_student(tmp_path, name="bsgxxxm8.zsav", compress=True)
    record = _one(path)
    assert record["kind"] == "zsav" and record["read"] is True
    assert _names(record["candidates"]["identifiers"]) == ["IDSTUD"]


def test_a_file_pyreadstat_cannot_parse_is_reported(tmp_path):
    output = dr.describe([str(_broken_sav(tmp_path))])
    record = output["files"][0]
    assert record["read"] is True and record["read_error"]
    counts = dr.describe([str(_broken_sav(tmp_path))], counts_only=True)["files"][0]
    assert counts["read_error"] and ":" not in counts["read_error"]  # its type only


# ---------------------------------------------------------------------------
# M4: counts only
# ---------------------------------------------------------------------------
def test_counts_only_writes_no_name_label_pattern_or_path(tmp_path):
    folder = tmp_path / "dataset_h_like"
    folder.mkdir()
    csv_path = folder / "QZXFILE.csv"
    names = [f"QZXALPHA0{k}" for k in range(1, 6)] + ["QZXWGT", "QZXID", "QZXOTHER"]
    csv_path.write_text(",".join(names) + "\n" + ",".join(str(7301 + i) for i in range(len(names))) + "\n",
                        encoding="utf-8")
    sav_cols = {f"QZYBETA{k}": [1.5 + k, 2.5 + k, 3.5 + k] for k in range(1, 4)}
    sav_cols["QZYKEY"] = [11.0, 12.0, 13.0]
    sav_labels = {"QZYKEY": "QZY key label", **{f"QZYBETA{k}": f"QZY beta weight {k}" for k in range(1, 4)}}
    sav_path = _sav(folder / "QZYFILE.sav", sav_cols, labels=sav_labels,
                    measure={"QZYKEY": "nominal", **{f"QZYBETA{k}": "scale" for k in range(1, 4)}})
    output = dr.describe([str(csv_path), str(sav_path)], subset=("QZYKEY", "11"), counts_only=True)
    text = json.dumps(output, ensure_ascii=False)
    for token in names + list(sav_cols) + ["QZXALPHA", "QZYBETA", "QZY key", "QZXFILE", "QZYFILE",
                                           "dataset_h_like", "beta weight"]:
        assert token not in text, token
    csv_record, sav_record = output["files"]
    assert csv_record["file"] == "file 1" and csv_record["columns"] == 8
    assert csv_record["numbered_families"] == {"count": 1, "sizes": {"host_only": True, "value": [[5, 1]]}}
    assert csv_record["kinds_found"] == {"numbered_set_by_name": 1, "named_like_weight": 1,
                                         "named_like_identifier": 1, "named_like_plausible_value": 0}
    assert sav_record["kinds_found"]["replicate_set"] == 1 and sav_record["kinds_found"]["identifier"] == 0
    assert output["call"] == {"n_files": 2, "subset_given": True, "counts_only": True}


# ---------------------------------------------------------------------------
# P5 item 18 and S6: what the reader opens and writes
# ---------------------------------------------------------------------------
def _snapshot(folder: Path) -> dict:
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(folder.iterdir())}


def test_the_reader_opens_only_the_files_named_and_writes_only_its_output(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "data_registry" / "datasets").mkdir(parents=True)
    (repo / "data_registry" / "datasets" / "a_dataset.yaml").write_text("name: a_dataset\n")
    (repo / "skills" / "a_skill").mkdir(parents=True)
    (repo / "skills" / "a_skill" / "SKILL.md").write_text("# a skill\n")
    data = repo / "data" / "raw" / "testbed"
    data.mkdir(parents=True)
    sav = timss_like_student(data)
    zsav = timss_like_student(data, name="bsgyyym8.zsav", compress=True)
    csv_path = small_csv(data)
    listed = []
    for name, payload in [("Guide.pdf", b"%PDF-1.4\n"), ("BUNDLE.zip", b"PK\x03\x04z"),
                          ("Codebook.xlsx", b"PK\x03\x04w"), ("data.dta", b"d"), ("prog.sps", b"x")]:
        (data / name).write_bytes(payload)
        listed.append(data / name)
    por = data / "port.por"
    pyreadstat.write_por(pd.DataFrame({"A": [1.0, 2.0]}), str(por))
    listed.append(por)
    before = _snapshot(data)
    out = tmp_path / "listing"
    monkeypatch.chdir(repo)

    opened: list[tuple[str, str, str]] = []

    def wrap(label, real, path_index=0):
        def spy(*args, **kwargs):
            target = args[path_index] if len(args) > path_index else kwargs.get("file")
            mode = ""
            if label in ("open", "io.open"):
                mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
            opened.append((label, str(target), str(mode)))
            return real(*args, **kwargs)
        return spy

    with monkeypatch.context() as m:
        for name in ("read_sav", "read_por", "read_dta", "read_sas7bdat", "read_xport", "read_sas7bcat"):
            m.setattr(pyreadstat, name, wrap(f"pyreadstat.{name}", getattr(pyreadstat, name)))
        for name in ("read_file_in_chunks", "read_file_multiprocessing"):
            m.setattr(pyreadstat, name, wrap(f"pyreadstat.{name}", getattr(pyreadstat, name), 1))
        m.setattr(builtins, "open", wrap("open", builtins.open))
        m.setattr(io, "open", wrap("io.open", io.open))
        m.setattr(os, "open", wrap("os.open", os.open))
        m.setattr(zipfile, "ZipFile", wrap("zipfile.ZipFile", zipfile.ZipFile))
        m.setattr(tarfile, "open", wrap("tarfile.open", tarfile.open))
        m.setattr(gzip, "open", wrap("gzip.open", gzip.open))
        m.setattr(bz2, "open", wrap("bz2.open", bz2.open))
        m.setattr(lzma, "open", wrap("lzma.open", lzma.open))
        m.setattr(shutil, "unpack_archive", wrap("shutil.unpack_archive", shutil.unpack_archive))
        rc = dr.main(["--files", str(sav), str(zsav), str(csv_path), *map(str, listed), "--out", str(out)])
    assert rc == 0

    module_file = str(Path(dr.__file__).resolve())
    outputs = sorted(out.iterdir())
    assert len(outputs) == 1 and re.fullmatch(r"dataset_reader_[0-9a-f]{12}\.json", outputs[0].name)
    labels = {label for label, _, _ in opened}
    assert labels <= {"pyreadstat.read_sav", "open", "io.open"}, labels
    assert {Path(t).resolve() for label, t, _ in opened if label == "pyreadstat.read_sav"} == {
        sav.resolve(), zsav.resolve()}
    reads = {(str(Path(t).resolve())) for label, t, mode in opened
             if label in ("open", "io.open") and not set(mode) & set("wxa+")}
    writes = {(str(Path(t).resolve())) for label, t, mode in opened
              if label in ("open", "io.open") and set(mode) & set("wxa+")}
    assert reads == {str(csv_path.resolve()), module_file}
    assert writes == {str(outputs[0].resolve())}
    for _, target, _ in opened:
        parts = Path(target).resolve().parts
        assert "data_registry" not in parts and "skills" not in parts
        assert Path(target).resolve() not in {p.resolve() for p in listed}
    assert _snapshot(data) == before  # nothing written into the data's folder


def test_the_command_line_writes_one_json_and_refuses_what_it_must(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    sav = link_file(data)
    out = tmp_path / "out"
    assert dr.main(["--files", str(sav), "--out", str(out)]) == 0
    printed = capsys.readouterr().out.strip()
    written = sorted(out.iterdir())
    assert len(written) == 1 and printed == str(written[0])
    output = json.loads(written[0].read_text(encoding="utf-8"))
    assert output["schema"] == dr.SCHEMA and output["call"]["files"] == [str(sav)]
    assert output["reader"]["sha256"] == __import__("hashlib").sha256(
        Path(dr.__file__).read_bytes()).hexdigest()
    assert dr.main(["--files", str(sav), "--out", str(out)]) == 2  # never overwritten
    assert "is not overwritten" in capsys.readouterr().err
    assert dr.main(["--files", str(sav), "--out", str(data / "listing")]) == 2
    assert not (data / "listing").exists()
    with pytest.raises(dr.ReaderError, match="not a file"):  # a folder is never walked
        dr.describe([str(data)])
    assert dr.main(["--files", str(sav), "--subset", "CNT", "--out", str(out)]) == 2
    assert sorted(out.iterdir()) == written


def test_out_is_refused_in_a_links_folder_and_above_a_data_folder(tmp_path, capsys):
    """Should 5 and could 2 of the diff review: a named link's own folder is
    protected as well as its target's, and an --out that holds a data folder
    at any depth (such as data/raw/) is refused; nothing is written."""
    real_folder = tmp_path / "store"
    real_folder.mkdir()
    real = small_csv(real_folder, name="real.csv")
    data = tmp_path / "data" / "raw"
    data.mkdir(parents=True)
    link = data / "linked.csv"
    link.symlink_to(real)
    for out in (data / "listing", real_folder / "listing", tmp_path / "data", tmp_path):
        assert dr.main(["--files", str(link), "--out", str(out)]) == 2, out
        assert not (out.exists() and any(out.glob("dataset_reader_*.json"))), out
    err = capsys.readouterr().err
    assert "--out lies in the folder of a file it reads" in err
    assert "--out holds the folder of a file it reads" in err
    elsewhere = tmp_path / "listings" / "one"
    assert dr.main(["--files", str(link), "--out", str(elsewhere)]) == 0
    assert len(list(elsewhere.glob("dataset_reader_*.json"))) == 1


def test_out_is_refused_above_a_dataset_folder_that_is_a_link(tmp_path, capsys):
    """Could 1 of the second look: the dataset's folder is a link
    (data/raw/DSX to a folder elsewhere) and the file is named through it.
    Each path is compared as named and resolved, so data/raw/ and data/ stay
    protected; the reviewer's probe3.py case 3 found them allowed at 28d8940."""
    store = tmp_path / "store" / "DSX"
    store.mkdir(parents=True)
    small_csv(store, name="x.csv")
    raw = tmp_path / "repo" / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "DSX").symlink_to(store, target_is_directory=True)
    named = raw / "DSX" / "x.csv"
    away = tmp_path / "away"
    away.mkdir()
    (raw / "DSX" / "OUTLINK").symlink_to(away, target_is_directory=True)
    # The last: named inside the dataset folder, resolved away from it (only the
    # comparison as named sees it).
    for out in (raw / "DSX" / "listing", raw, raw.parent, store / "listing", tmp_path / "store",
                raw / "DSX" / "OUTLINK"):
        assert dr.main(["--files", str(named), "--out", str(out)]) == 2, out
        assert not (out.exists() and any(out.glob("dataset_reader_*.json"))), out
    assert "--out holds the folder of a file it reads" in capsys.readouterr().err
    assert not any(away.iterdir())
    elsewhere = tmp_path / "elsewhere"
    assert dr.main(["--files", str(named), "--out", str(elsewhere)]) == 0
    assert len(list(elsewhere.glob("dataset_reader_*.json"))) == 1


def test_out_that_is_a_link_into_a_data_folder_is_refused(tmp_path):
    """Should 1 of the third look: an --out that is itself a link into a data
    folder (named elsewhere, resolved inside it) is refused; only the resolved
    comparison of --out sees it."""
    data = tmp_path / "data" / "raw" / "DS"
    (data / "sub").mkdir(parents=True)
    named = small_csv(data, name="x.csv")
    links = tmp_path / "listings"
    links.mkdir()
    (links / "to_data").symlink_to(data, target_is_directory=True)
    (links / "to_sub").symlink_to(data / "sub", target_is_directory=True)
    before = _snapshot(data)
    for out in (links / "to_data", links / "to_sub"):
        assert dr.main(["--files", str(named), "--out", str(out)]) == 2, out
    assert _snapshot(data) == before and not any((data / "sub").iterdir())


def test_a_linked_file_named_through_a_linked_folder(tmp_path):
    """Could 2 of the third look: the named file is a link (to a file
    elsewhere) and is named through a folder that is a link. --out at the
    unresolved data folder is refused, and so is --out in or above the folder
    that holds the linked file itself (only the named folder resolved sees
    those)."""
    store = tmp_path / "store" / "DSX"
    store.mkdir(parents=True)
    real_place = tmp_path / "real_place"
    real_place.mkdir()
    real = small_csv(real_place, name="real.csv")
    (store / "x.csv").symlink_to(real)
    raw = tmp_path / "repo" / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "DSX").symlink_to(store, target_is_directory=True)
    named = raw / "DSX" / "x.csv"
    for out in (raw, raw / "DSX" / "listing", store / "listing", store, tmp_path / "store"):
        assert dr.main(["--files", str(named), "--out", str(out)]) == 2, out
        assert not (out.exists() and any(out.glob("dataset_reader_*.json"))), out
    elsewhere = tmp_path / "elsewhere"
    assert dr.main(["--files", str(named), "--out", str(elsewhere)]) == 0
    assert len(list(elsewhere.glob("dataset_reader_*.json"))) == 1


# ---------------------------------------------------------------------------
# Should 1 of the diff review: the seven clauses its mutants passed (pins)
# ---------------------------------------------------------------------------
def test_clause_1_a_weight_with_a_value_label_on_a_real_code_is_no_weight(tmp_path):
    cols = {"SCHWGT": [3.25, 4.25, 5.25], "TOTWGT": [21.5, 22.5, 23.5]}
    path = _sav(tmp_path / "labelledweight.sav", cols,
                labels={"SCHWGT": "SCHOOL WEIGHT", "TOTWGT": "TOTAL STUDENT WEIGHT"},
                measure={c: "scale" for c in cols}, value_labels={"SCHWGT": {3.25: "Lowest stratum"}})
    assert _names(_one(path)["candidates"]["weights"]) == ["TOTWGT"]


def test_clause_2_a_plausible_value_with_a_value_label_on_a_real_code_is_left_out(tmp_path):
    cols = {f"PV{k}SCIE": [470.5 + k, 480.5 + k, 490.5 + k] for k in range(1, 4)}
    path = _sav(tmp_path / "labelledpv.sav", cols,
                labels={f"PV{k}SCIE": f"Plausible Value {k} in Science" for k in range(1, 4)},
                measure={c: "scale" for c in cols}, value_labels={"PV3SCIE": {473.5: "Top coded"}})
    pv = _one(path)["candidates"]["plausible_value_sets"]
    assert [(s["members"], s["left_out"]) for s in pv] == [
        (["PV1SCIE", "PV2SCIE"], [{"name": "PV3SCIE", "why": "value labels on real codes"}])]


def test_clause_3_a_zone_must_be_nominal(tmp_path):
    cols = {"TZOFFSET": [1.5, -2.5, 3.5, 0.5], "JKZONE": [1.0, 2.0, 1.0, 2.0], "JKREP": [0.0, 1.0, 1.0, 0.0]}
    path = _sav(tmp_path / "zones.sav", cols,
                labels={"TZOFFSET": "TIME ZONE OFFSET", "JKZONE": "JACKKNIFE ZONE",
                        "JKREP": "JACKKNIFE REPLICATE CODE"},
                measure={"TZOFFSET": "scale", "JKZONE": "nominal", "JKREP": "nominal"})
    pairs = _one(path)["candidates"]["jackknife_pairs"]
    assert [(p["zone"], p["replicate_code"], p["pairing"]) for p in pairs] == [
        ("JKZONE", "JKREP", "the file's one zone and one replicate code")]


def test_clause_4_a_candidate_with_decimals_stays_out_of_the_pair_search(tmp_path):
    cols = {"IDA": [1.0, 1.0, 2.0, 2.0], "IDB": [5.0, 5.0, 6.0, 6.0], "DECX": [1.5, 2.5, 3.5, 4.5]}
    record = _one(_sav(tmp_path / "decimals.sav", cols, measure={c: "nominal" for c in cols},
                       formats={"IDA": "F1.0", "IDB": "F1.0", "DECX": "F4.1"}))
    assert _single(record, "DECX")["outcome"] == "not whole numbers"
    pair = record["candidates"]["identifier_search"]["pair_search"]
    assert pair["made"] is True and pair["candidates_taken"] == ["IDA", "IDB"]
    assert record["candidates"]["composite_keys"] == []  # (IDA, DECX) would be unique


def test_clause_5_the_cap_counts_from_the_subsets_first_row(tmp_path, monkeypatch):
    n = 30
    cols = {"CNT": ["QQZ"] * 10 + ["USA"] * 20, "IDA": [9001.0 + i for i in range(n)],
            "IDB": [float(i % 7) for i in range(n)], "IDC": [float(i % 5) for i in range(n)]}
    path = _sav(tmp_path / "latesubset.sav", cols, measure={c: "nominal" for c in cols})
    monkeypatch.setattr(dr, "CELL_CAP", 30)  # 3 candidates: a window of 10 rows
    record = _one(path, subset=("CNT", "USA"))
    search = record["candidates"]["identifier_search"]
    assert record["subset"]["rows_in_subset"]["value"] == 20
    assert search["rows_tested"]["value"] == 10 and search["cells_read"]["value"] == 30
    assert _names(record["candidates"]["identifiers"]) == ["IDA"]


def test_clause_6_no_csv_row_is_read(tmp_path, monkeypatch):
    path = tmp_path / "big.csv"
    header = b"CNTSTUID,W_FSTUWT,PV1MATH,PV2MATH\n"
    path.write_bytes(header + b"".join(b"%d,1.5,400.5,401.5\n" % (84012001 + i) for i in range(5000)))
    counted = []
    real_open = builtins.open

    class Counting:
        def __init__(self, handle):
            self.handle, self.bytes = handle, 0
            counted.append(self)

        def _count(self, data):
            self.bytes += len(data)
            return data

        def readline(self, *args):
            return self._count(self.handle.readline(*args))

        def read(self, *args):
            return self._count(self.handle.read(*args))

        def readlines(self, *args):
            lines = self.handle.readlines(*args)
            self.bytes += sum(len(line) for line in lines)
            return lines

        def __iter__(self):
            for line in self.handle:
                yield self._count(line)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def __getattr__(self, name):
            return getattr(self.handle, name)

    def counting_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        return Counting(handle) if Path(file) == path else handle

    monkeypatch.setattr(builtins, "open", counting_open)
    record = _one(path)
    monkeypatch.undo()
    assert _names(record["variables"]) == ["CNTSTUID", "W_FSTUWT", "PV1MATH", "PV2MATH"]
    assert [c.bytes for c in counted] == [len(header)]  # the header line, and no byte more


def test_clause_7_a_system_missing_value_is_no_value(tmp_path):
    ids = [7301001.0, None, 7301003.0, 7301004.0, None, 7301006.0, 7301007.0, None, 7301009.0, 7301010.0]
    record = _one(_sav(tmp_path / "sysmis.sav", {"IDX": ids}, measure={"IDX": "nominal"},
                       formats={"IDX": "F8.0"}))
    entry = _single(record, "IDX")
    assert entry["outcome"] == "unique where present"
    assert entry["rows_system_missing"]["value"] == 3 and entry["rows_with_value"]["value"] == 7
    assert record["candidates"]["identifiers"] == []


# ---------------------------------------------------------------------------
# Words; the module's own text; requirements
# ---------------------------------------------------------------------------
def test_whole_words_and_labels_apart_from_their_number():
    assert dr.names_a_weight("FINAL STUDENT REPLICATE BRR-FAY WEIGHT80")
    assert not dr.names_a_weight("Growth Mindset (WLE)")
    assert not dr.names_a_weight("Sum of W_FSTUWT")
    assert dr.names_a_weight("SUM OF STUDENT WEIGHTS") and dr.says_weight_derived("SUM OF STUDENT WEIGHTS")
    assert not dr.says_weight_derived("TOTAL STUDENT WEIGHT")
    assert dr.says_plausible_value("INTERN. MATH BENCH REACHED WITH 1ST PV")
    assert dr.label_apart_from_number("1ST PLAUSIBLE VALUE") == dr.label_apart_from_number("2ND PLAUSIBLE VALUE")
    assert dr.label_apart_from_number("REPLICATE WEIGHT1") == dr.label_apart_from_number("REPLICATE WEIGHT80")
    assert dr.label_apart_from_number("SCHOOL WEIGHT FACTOR") != dr.label_apart_from_number("CLASS WEIGHT FACTOR")


def test_no_wave_prefixed_name_in_the_module_or_this_file():
    """C6: the module's own text and this file hold no name in the one-letter
    wave-prefix form (a letter, a digit 1 to 5, then letters), which the
    project's leak test guards, in either case (could 5 of the diff review);
    fixture names are neutral or PISA- and TIMSS-like."""
    pattern = re.compile(r"\b[A-Z][1-5][A-Z]{2,}[A-Z0-9_]*\b", re.IGNORECASE)
    for path in (Path(dr.__file__), Path(__file__)):
        hit = pattern.search(path.read_text(encoding="utf-8"))
        assert hit is None, (path.name, hit.group() if hit else None)


def test_requirements_pin_the_pyreadstat_these_tests_pin():
    lines = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "pyreadstat==1.3.7" in [line.split("#", 1)[0].strip() for line in lines]
    assert pyreadstat.__version__ == "1.3.7"
