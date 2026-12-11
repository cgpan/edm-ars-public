"""A generic reader of a dataset's files: the dataset stage's part 5 (batch 53).

Usage::

    python -m src.dataset_reader --files <file> [<file> ...]
        [--subset <column>=<value>] [--counts-only] --out <folder>

It reads the files the caller names, and only those: it never walks a folder
(it cannot know that a file holds one country's rows, and does not guess). It
writes one JSON describing them into ``--out``, named
``dataset_reader_<12 hex digits>.json`` (a hash of the reader's code and of
the call; the path is printed, and an existing file is never overwritten). It
reports each file's identifier candidates and composite keys, weights,
replicate sets and jackknife pairs, plausible-value sets and other numbered
sets, declared missing codes and value labels, each with the rule that made
it and the rows it was tested on. No name of any one dataset is written in
its rules; its label words (below) are a list all the same, English, chosen
with PISA's and TIMSS's labels in view.

It decides nothing about an analysis. "Role" means only what a variable is,
by its measure, its labels and its family: which weight an analysis uses, and
how replicates combine (Fay's factor, the jackknife's formula), are for the
documentation (the stage's part 4). Nothing in a run calls this module yet.
Its spec is the batch's note, ``docs/b53_design.md`` in the review folder
(the top block "After the look" holds over the rest).

What it opens
-------------
- A SAV or ZSAV file (by its suffix, any case): through ``pyreadstat.read_sav``
  only, always with ``user_missing=True`` and ``output_format="dict"`` (no data
  frame is built): its declarations once, then rows for the identifier tests
  (below).
- A CSV: its first line only, through ``open``, at most
  ``CSV_HEADER_BYTE_CAP`` bytes, decoded as UTF-8 (a byte-order mark dropped),
  else as Latin-1; its delimiter sniffed among comma, semicolon, tab and bar
  (a comma when the sniffer cannot tell). No CSV row is read.
- Every other kind is listed by kind (its suffix), size and name and never
  opened: archives (zip, gz, tar, tgz, 7z, rar, bz2, xz, z and split parts
  such as z01), DTA, SAS7BDAT, POR, XPT, syntax (SPS, SAS, DO, DCT), DAT,
  XLSX, XLS, PDF and anything else. Documentation is listed this way when the
  caller names its files; nothing is converted.
- Its own source file, read once for the code hash it writes.
- It writes one file, the output, and refuses an ``--out`` folder that is,
  lies inside, or holds at any depth the folder of any file it is given: the
  folder of the name as given (a link's own folder) and the folder of the file
  it resolves to, every path compared both as named (absolute) and resolved,
  so that a dataset folder that is a link keeps ``data/`` and ``data/raw/``
  protected. It opens nothing it is not named (so nothing under
  ``data_registry/`` or ``skills/``).

Rows read, and the cost bound
-----------------------------
Rows are read only for the subset's column and the identifier candidates'
columns, in chunks of at most ``CHUNK_CELLS`` cells per call, as the file's
own types (``pyreadstat`` has no row filter, so the subset is taken here).
Every other variable's rows are never read, and it has no row counts. With a
subset, its column is read on every row first; the candidates' columns are
then read from the subset's first row. The single-column tests read at most
``CELL_CAP`` cells per file (candidates times rows read, counted from the
first row read): past it they run on the subset's first rows up to the cap,
and the output says so. The file is never kept whole (with a subset, every row
is parsed for the subset's column): the values kept are at most ``CELL_CAP``
doubles (40 MB at the default cap) with a one-byte mark each, and the subset's
row positions. Time is not measured.

Words
-----
Label words are whole words: maximal runs of the letters A to Z, any case, so
digits, underscores, punctuation and spaces separate words ("WEIGHT1" holds
the word WEIGHT; "W_FSTUWT" holds W and FSTUWT; "GROWTH" holds no WT).

- A weight: WEIGHT, WGT or WT, or the plural of one (WEIGHTS, WGTS, WTS).
- Weight-derived: SUM, NUMBER or COUNT, or the words TOTAL OF in sequence.
- A plausible value: PV, or PLAUSIBLE then VALUE or VALUES.
- A zone: ZONE. A replicate code: REPLICATE.
- Labelled like missing: MISSING, INVALID or OMITTED, or the words NOT
  APPLICABLE or NOT REACHED in sequence.

Codes (rule 28; S2)
-------------------
A variable's declared missing values and ranges are read only with
``user_missing=True`` (a default read returns none). A value label's code is a
missing code when the file declares it missing (a declared value, or inside a
declared range), else a real code. Real codes labelled like missing are
reported on their own list (``labelled_like_missing_not_declared``) and no
rule uses that list: such a code counts as a real code. "No value labels on
real codes" means the variable labels no real code.

A numbered family (S1)
----------------------
Two or more names equal apart from one run of digits, the index: the name's
last run of digits, wherever it sits (``PV1MATH`` to ``PV10MATH``,
``BSMMAT01`` to ``BSMMAT05``, ``W_FSTURWT1`` to ``W_FSTURWT80``); every other
character, other digits included, must match. When some indices are padded
with zeros (``001``), the names whose index has that width form one family
and the others another (``RWT1`` to ``RWT80`` beside ``RWT001`` to ``RWT200``
are two families). After that split a number repeats within a family only
where a name repeats (a CSV header can hold a name twice), and such names stay
in one family. A family is written with its pattern, the index as ``{n}``
(``PV{n}MATH``).
Labels are not compared, except for a replicate set.

Plausible values (rule 29)
--------------------------
A numbered family's members that are scale, numeric, with no value labels on
real codes and labels that say PV or PLAUSIBLE VALUE: two or more make a
plausible-value set, and the family's other members are listed as left out,
each with its reason. A nominal variable with value labels on real codes (a
benchmark flag "... WITH 1ST PV") is never a member.

Weights (rule 30; M2)
---------------------
- Weight-derived: any variable whose label names a weight and says SUM,
  NUMBER, COUNT or TOTAL OF ("SUM OF STUDENT WEIGHTS") is reported as
  weight-derived, never as a weight ("TOTAL STUDENT WEIGHT" says TOTAL, not
  TOTAL OF).
- A weight: scale, numeric, no value labels on real codes, a label that names
  a weight, and not weight-derived.
- A replicate set: two or more weights of one numbered family whose labels
  match apart from their number (each run of digits, with an ordinal ending
  such as 1ST, read as the number). A weight whose label differs from the
  others of its family ("SCHOOL WEIGHT FACTOR", "CLASS WEIGHT FACTOR") is no
  member of a replicate set: it stays a single weight, naming its family and
  why.
- A jackknife pair: a zone (nominal, its label says ZONE) and a replicate code
  (nominal, its label says REPLICATE and not ZONE): "named so" means the
  label. With one of each in a file they pair. With more, a zone and a code
  pair when their labels are equal once the words ZONE, REPLICATE and CODE
  are taken out; a zone or a code in more than one such pair is marked
  ambiguous, and one with no partner is listed alone.

Identifiers (rule 31; M1; S3)
-----------------------------
- Candidates: nominal, numeric, with no value labels on real codes. A string
  variable is never a candidate.
- The single-column test, made on every candidate, on the rows tested:
  system-missing values and declared missing codes are counted (by code or by
  range) and set apart; the values left must be whole numbers, at least two,
  all distinct. An identifier needs a value on every row tested (no
  system-missing value, no declared missing code): then the outcome is
  "unique". A candidate whose values are all distinct but that has no value
  on some rows tested is "unique where present": no identifier, and its
  ``coverage`` says so in words ("no value on some rows tested"; the counts
  are host_only). Otherwise "not unique", "not whole numbers" (left out of
  the pair search), or "not tested" (fewer than two values).
- Fewer than two rows to test (an empty or one-row subset, a file without the
  subset's column, a subset value not of the column's type, a file of one
  row): every candidate is "not tested", never unique.
- The pair search is made only when no candidate is "unique" (a candidate
  "unique where present" does not stop it). It takes the "not unique"
  candidates with a value on every row tested, and a pair key needs both
  columns present on every row tested: a pair unique on every row tested is
  a composite key. "Unique within a parent" is the same test (A is unique
  within each value of B exactly when the pair is unique), so it is one
  outcome. At most ``PAIR_CANDIDATE_CAP`` candidates (435 pairs at the
  default) are taken, whole-number print formats (F or N with no decimals,
  COMMA or DOT likewise) first, then in file order; the rest are listed as
  past the cap. "Not tested" for a true identifier counts as a false
  negative. A candidate unique by chance (a whole-number continuous variable
  declared nominal) is still "unique", and then no pair is searched.
- Each composite key carries ``caution``. When a candidate of the same file
  or subset is "unique where present", ``caution`` names it (or them) and says
  that on a small file a pair can be unique by chance; otherwise it is null.
- A known misfire, pinned by a test (the diff review's second look): a true
  identifier whose declared missing code sits on a few rows has a gap, so it
  is "unique where present", no identifier (its declared codes are still left
  out of the test). On a small file the pair search may then report a key
  that is unique only by chance, such as a unit number with a jackknife zone;
  such a key's ``caution`` names the identifier.
- Not searched: keys of three columns, labelled grouping codes (a country
  code with value labels is no candidate), string identifiers.

A CSV (P3)
----------
Its names; the numbered families found by name (as above); "not declared" for
labels, measures, types, missing codes and value labels; rows "not counted";
identifiers "not established". No weight, plausible-value set or identifier
is claimed from names: a name that looks like one is listed as "named like",
"not established", by these patterns on the name (any case):

- like a weight: a run of letters that holds WGT or WEIGHT, or ends in WT;
- like an identifier: a run of letters that is ID, or starts or ends in ID;
- like a plausible value: PV then a digit, at the name's start or after a
  character that is not a letter.

Fields marked host_only (S4)
----------------------------
Each set's size, every row count and every count of distinct values is
written as ``{"host_only": true, "value": n}``: part 4 does not show it to the
model, so that no check is fed the number it then checks. The members of each
set are shown by name, so a model can count them: the mark does not stop a
circular count by itself; part 4's passage check (the number must be in the
cited passage) is the guard.

Counts only (``--counts-only``; M4)
-----------------------------------
For a dataset whose names must not be written: per file only its position
("file 1"), kind, size, its count of columns, the count of its numbered
families and their sizes, and the count of each kind of candidate found. No
path, variable name, label, pattern, "named like" line or subset column is
written, and a read error is written as its type only.

No value from a data row
------------------------
The output holds names, labels, declared codes and value labels (all
declarations), the caller's own arguments, and counts. No value of a data
row is written: distinct values and missing rows are only counted.

Schema
------
One line per object: its name, then its keys in order. The tests read these
lines and compare every object of the output with them.

    output: schema, reader, mode, call, caps, limits, files
    reader: module, sha256
    call (full): files, subset, counts_only
    call (counts-only): n_files, subset_given, counts_only
    call subset: column, value
    caps: cells_read_per_file, pair_candidates, pairs, chunk_cells, csv_header_bytes
    file (listed): path, kind, read, why_not_read, bytes
    file (not readable): path, kind, read, bytes, read_error
    file (sav): path, kind, read, bytes, encoding, rows_in_file, subset, variables, candidates
    file (csv): path, kind, read, bytes, encoding, delimiter, rows_in_file, subset, variables, candidates
    file (counts-only, listed): file, kind, read, why_not_read, bytes
    file (counts-only, not readable): file, kind, read, bytes, read_error
    file (counts-only): file, kind, read, bytes, columns, numbered_families, kinds_found
    file subset: column, value, status, rows_in_subset
    variable (sav): name, label, measure, type, format, value_labels, labelled_like_missing_not_declared, declared_missing
    variable (csv): name, label, measure, type, value_labels, declared_missing
    value_labels: real_codes, missing_codes
    declared_missing: values, ranges
    candidates (sav): identifier_search, identifiers, composite_keys, weights, weight_derived, replicate_sets, jackknife_pairs, plausible_value_sets, other_numbered_sets
    candidates (csv): identifiers, numbered_sets_by_name, named_like
    identifier_search: candidates, rows_tested, rows_rule, cells_read, single_column, pair_search
    single_column: name, format, whole_number_format, outcome, why, coverage, rows_with_value, distinct_values, rows_system_missing, rows_missing_by_code, rows_missing_by_range
    missing_by_code: code, rows
    missing_by_range: range, rows
    pair_search: made, why, candidates_taken, candidates_past_cap, pairs_tested
    identifier: name, rule, rows_tested, rows_rule
    composite_key: names, rule, rows_tested, rows_rule, caution
    weight: name, label, rule, rows_tested, in_numbered_family, why_not_in_a_replicate_set
    weight_derived: name, label, measure, rule, rows_tested
    replicate_set: pattern, members, n_members, rule, rows_tested
    jackknife_pair: zone, replicate_code, rule, pairing, rows_tested
    plausible_value_set: pattern, members, n_members, left_out, rule, rows_tested
    left_out: name, why
    other_numbered_set: pattern, members, n_members, rule, rows_tested
    numbered_set_by_name: pattern, members, n_members, rule, status
    named_like: kind, pattern, names, status
    numbered_families: count, sizes
    kinds_found (sav): identifier, composite_key, weight, weight_derived, replicate_set, jackknife_pair, plausible_value_set, other_numbered_set
    kinds_found (csv): numbered_set_by_name, named_like_weight, named_like_identifier, named_like_plausible_value
    host_only: host_only, value

Value labels and declared missing values are lists, a code with its label as
``[code, label]`` and a range as ``[low, high]``; a whole-number code is
written as an integer, and an open range end as "LOWEST" or "HIGHEST".

Limits
------
Written into every output as ``limits`` (``_limits``): the kinds read; a CSV
declares nothing; measures taken as declared (an unknown or ordinal variable is
no identifier candidate, weight, plausible value, zone or replicate code, but
can still be weight-derived and a member of an other numbered set); English
label words; codes labelled like missing but not declared; what the
identifier search does not reach; the caps; no analysis decided; what
host_only does not do.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from array import array
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Iterator, Sequence

import pyreadstat

SCHEMA = "edm-ars dataset_reader 1"
MODULE_PATH = "src/dataset_reader.py"

# The caps. Module constants, so that the tests can lower them to reach the
# branches past them on small fixtures.
CELL_CAP = 5_000_000
PAIR_CANDIDATE_CAP = 30
CHUNK_CELLS = 1_000_000
CSV_HEADER_BYTE_CAP = 16 * 1024 * 1024

READ_KINDS = {"sav": "sav", "zsav": "zsav", "csv": "csv"}
ARCHIVE_KINDS = frozenset({"zip", "gz", "tgz", "tar", "bz2", "xz", "7z", "rar", "z"})
_SPLIT_ARCHIVE_PART = re.compile(r"^z\d\d$")

WEIGHT_WORDS = frozenset({"WEIGHT", "WEIGHTS", "WGT", "WGTS", "WT", "WTS"})
DERIVED_WORDS = frozenset({"SUM", "NUMBER", "COUNT"})
DERIVED_PHRASES = (("TOTAL", "OF"),)
PV_WORDS = frozenset({"PV"})
PV_PHRASES = (("PLAUSIBLE", "VALUE"), ("PLAUSIBLE", "VALUES"))
ZONE_WORDS = frozenset({"ZONE"})
REPLICATE_WORDS = frozenset({"REPLICATE"})
PAIRING_WORDS = frozenset({"ZONE", "REPLICATE", "CODE"})
MISSING_LIKE_WORDS = frozenset({"MISSING", "INVALID", "OMITTED"})
MISSING_LIKE_PHRASES = (("NOT", "APPLICABLE"), ("NOT", "REACHED"))

NAMED_LIKE_PATTERNS = {
    "weight": "a run of letters that holds WGT or WEIGHT, or ends in WT",
    "identifier": "a run of letters that is ID, or starts or ends in ID",
    "plausible_value": "PV then a digit, at the name's start or after a character that is not a letter",
}

DECLARATIONS_ONLY = "declarations only: no row read"
EVERY_ROW = "a value on every row tested"
SOME_ROWS_EMPTY = "no value on some rows tested"
NOT_DECLARED = "not declared"
NOT_ESTABLISHED = "not established"

RULES = {
    "identifier": (
        "rule 31: a candidate (nominal, numeric, no value labels on real codes) "
        "with a value on every row tested (no system-missing value, no declared "
        "missing code), whole numbers, all distinct"
    ),
    "composite_key": (
        "rule 31: a pair of candidates, both with a value on every row tested, "
        "unique on every row tested (a composite key; the same test as 'unique "
        "within a parent'); searched only when no candidate is unique alone"
    ),
    "weight": (
        "rule 30: scale, numeric, no value labels on real codes, the label "
        "names a weight (WEIGHT, WGT or WT, or a plural, as whole words), not "
        "weight-derived"
    ),
    "weight_derived": (
        "rule 30: the label names a weight and says SUM, NUMBER, COUNT or "
        "TOTAL OF: weight-derived, not a weight"
    ),
    "replicate_set": (
        "rule 30: two or more weights of one numbered family whose labels "
        "match apart from their number"
    ),
    "jackknife_pair": (
        "rule 30: a zone (nominal, its label says ZONE) and a replicate code "
        "(nominal, its label says REPLICATE and not ZONE)"
    ),
    "plausible_value_set": (
        "rule 29: two or more members of a numbered family that are scale, "
        "numeric, with no value labels on real codes and labels saying PV or "
        "PLAUSIBLE VALUE"
    ),
    "numbered_family": (
        "S1: two or more names equal apart from their last run of digits, "
        "wherever it sits"
    ),
}


class ReaderError(Exception):
    """A call the reader refuses: it writes nothing."""


# ---------------------------------------------------------------------------
# Words, codes and names
# ---------------------------------------------------------------------------
_NOT_LETTERS = re.compile(r"[^A-Za-z]+")
_LAST_DIGIT_RUN = re.compile(r"^(.*?)(\d+)(\D*)$", re.DOTALL)
_NUMBER_IN_LABEL = re.compile(r"\d+(?:(?:ST|ND|RD|TH)(?![A-Za-z]))?", re.IGNORECASE)
_PV_NAME = re.compile(r"(?:^|[^A-Za-z])PV\d", re.IGNORECASE)
_WHOLE_FORMAT = re.compile(r"^(?:F|N|COMMA|DOT)\d+(?:\.0+)?$", re.IGNORECASE)


def words(text: str | None) -> list[str]:
    """The label's whole words, upper case: maximal runs of letters A to Z."""
    if not text:
        return []
    return [w.upper() for w in _NOT_LETTERS.split(str(text)) if w]


def _has_phrase(ws: Sequence[str], phrase: Sequence[str]) -> bool:
    n = len(phrase)
    return any(tuple(ws[i:i + n]) == tuple(phrase) for i in range(len(ws) - n + 1))


def names_a_weight(label: str | None) -> bool:
    return bool(set(words(label)) & WEIGHT_WORDS)


def says_weight_derived(label: str | None) -> bool:
    ws = words(label)
    return bool(set(ws) & DERIVED_WORDS) or any(_has_phrase(ws, p) for p in DERIVED_PHRASES)


def says_plausible_value(label: str | None) -> bool:
    ws = words(label)
    return bool(set(ws) & PV_WORDS) or any(_has_phrase(ws, p) for p in PV_PHRASES)


def labelled_like_missing(label: str | None) -> bool:
    ws = words(label)
    return bool(set(ws) & MISSING_LIKE_WORDS) or any(
        _has_phrase(ws, p) for p in MISSING_LIKE_PHRASES
    )


def label_apart_from_number(label: str | None) -> str:
    """The label in upper case with each number (an ordinal ending included) as #."""
    text = _NUMBER_IN_LABEL.sub("#", str(label or "")).upper()
    return " ".join(text.split())


def whole_number_format(fmt: str | None) -> bool:
    return bool(fmt) and bool(_WHOLE_FORMAT.match(str(fmt)))


def _code(x: Any) -> Any:
    """A declared code or bound as written out: an int when whole."""
    if isinstance(x, float):
        if math.isnan(x):
            return None
        if math.isinf(x):
            return "HIGHEST" if x > 0 else "LOWEST"
        if x.is_integer():
            return int(x)
    return x


def _host(value: Any) -> dict:
    return {"host_only": True, "value": value}


def numbered_families(names: Sequence[str]) -> list[dict]:
    """The numbered families of a list of names (S1), in the names' order.

    Each family is ``{"pattern", "members", "padded"}``; ``members`` are in
    the order of their index.
    """
    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for name in names:
        last = _LAST_DIGIT_RUN.match(name)
        if last is None:
            continue
        prefix, digits, suffix = last.groups()
        groups.setdefault((prefix, suffix), []).append((name, digits))
    families = []
    for (prefix, suffix), members in groups.items():
        for part, padded in _split_by_padding(members):
            if len(part) < 2:
                continue
            ordered = sorted(part, key=lambda m: (int(m[1]), m[1]))
            families.append({
                "pattern": f"{prefix}{{n}}{suffix}",
                "members": [m[0] for m in ordered],
                "padded": padded,
            })
    return families


def _split_by_padding(members: list[tuple[str, str]]) -> list[tuple[list, bool]]:
    widths = sorted({len(d) for _, d in members if len(d) > 1 and d.startswith("0")})
    if not widths:
        return [(members, False)]
    parts: list[tuple[list, bool]] = []
    rest = list(members)
    for width in widths:
        parts.append(([m for m in rest if len(m[1]) == width], True))
        rest = [m for m in rest if len(m[1]) != width]
    if rest:
        parts.append((rest, False))
    return parts


def _letter_runs_upper(name: str) -> list[str]:
    return words(name)


def named_like_weight(name: str) -> bool:
    return any("WGT" in r or "WEIGHT" in r or r.endswith("WT") for r in _letter_runs_upper(name))


def named_like_identifier(name: str) -> bool:
    return any(r == "ID" or r.startswith("ID") or r.endswith("ID") for r in _letter_runs_upper(name))


def named_like_plausible_value(name: str) -> bool:
    return bool(_PV_NAME.search(name))


# ---------------------------------------------------------------------------
# Declarations of a SAV file
# ---------------------------------------------------------------------------
@dataclass
class _Declared:
    values: list = field(default_factory=list)
    ranges: list = field(default_factory=list)

    @classmethod
    def from_ranges(cls, ranges: Any) -> "_Declared":
        out = cls()
        for item in ranges or ():
            lo, hi = item.get("lo"), item.get("hi")
            if lo == hi:
                out.values.append(lo)
            else:
                out.ranges.append((lo, hi))
        return out

    def hit(self, x: Any) -> tuple[str, int] | None:
        for i, v in enumerate(self.values):
            if x == v:
                return ("value", i)
        for i, (lo, hi) in enumerate(self.ranges):
            try:
                if lo <= x <= hi:
                    return ("range", i)
            except TypeError:
                continue
        return None


@dataclass
class _Var:
    name: str
    label: str | None
    measure: str
    numeric: bool
    fmt: str | None
    declared: _Declared
    real_codes: list
    missing_codes: list
    like_missing: list


def _sav_variables(meta: Any) -> list[_Var]:
    labels = meta.column_names_to_labels or {}
    measures = meta.variable_measure or {}
    kinds = meta.readstat_variable_types or {}
    formats = meta.original_variable_types or {}
    value_labels = meta.variable_value_labels or {}
    ranges = meta.missing_ranges or {}
    out = []
    for name in meta.column_names:
        declared = _Declared.from_ranges(ranges.get(name))
        real, missing, like = [], [], []
        for code, text in (value_labels.get(name) or {}).items():
            entry = [_code(code), text]
            if declared.hit(code) is not None:
                missing.append(entry)
            else:
                real.append(entry)
                if labelled_like_missing(text):
                    like.append(entry)
        out.append(_Var(
            name=name,
            label=labels.get(name),
            measure=measures.get(name) or "unknown",
            numeric=kinds.get(name) != "string",
            fmt=formats.get(name),
            declared=declared,
            real_codes=real,
            missing_codes=missing,
            like_missing=like,
        ))
    return out


def _variable_record(v: _Var) -> dict:
    return {
        "name": v.name,
        "label": v.label,
        "measure": v.measure,
        "type": "numeric" if v.numeric else "string",
        "format": v.fmt,
        "value_labels": {"real_codes": v.real_codes, "missing_codes": v.missing_codes},
        "labelled_like_missing_not_declared": v.like_missing,
        "declared_missing": {
            "values": [_code(x) for x in v.declared.values],
            "ranges": [[_code(lo), _code(hi)] for lo, hi in v.declared.ranges],
        },
    }


# ---------------------------------------------------------------------------
# Rows of a SAV file
# ---------------------------------------------------------------------------
def _read_meta(path: Path) -> Any:
    _, meta = pyreadstat.read_sav(
        str(path), metadataonly=True, user_missing=True, output_format="dict"
    )
    return meta


def _chunks(path: Path, columns: list[str], start: int, stop: int | None) -> Iterator[tuple[int, dict]]:
    """Rows [start, stop) of the named columns, in calls of at most CHUNK_CELLS cells."""
    step = max(1, CHUNK_CELLS // max(1, len(columns)))
    offset = start
    while stop is None or offset < stop:
        limit = step if stop is None else min(step, stop - offset)
        data, _ = pyreadstat.read_sav(
            str(path),
            usecols=list(columns),
            user_missing=True,
            output_format="dict",
            disable_datetime_conversion=True,
            row_offset=offset,
            row_limit=limit,
        )
        got = len(data.get(columns[0], ()))
        if got == 0:
            break
        yield offset, data
        offset += got
        if got < limit:
            break


def _as_double(x: Any) -> float:
    if x is None:
        return math.nan
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _subset_rows(path: Path, var: _Var, value: str, n_rows: int | None) -> tuple[array, str, int]:
    """The positions of the subset's rows (in order), the status, and the rows seen.

    The value is read as the column's type: a number for a numeric column (a
    value that is not a number matches no row), else text, trailing blanks
    ignored on both sides.
    """
    positions = array("q")
    if var.numeric:
        try:
            target: Any = float(value)
        except ValueError:
            return positions, "the value is not a number and the column is numeric: no row matches", 0
    else:
        target = value.rstrip()
    seen = 0
    for offset, data in _chunks(path, [var.name], 0, n_rows):
        column = data[var.name]
        for i, x in enumerate(column):
            if x is None:
                continue
            if var.numeric:
                if _as_double(x) == target:
                    positions.append(offset + i)
            elif str(x).rstrip() == target:
                positions.append(offset + i)
        seen = offset + len(column)
    return positions, "applied", seen


def _identifier_search(path: Path, cands: list[_Var], positions: array | None,
                       n_rows: int | None, blocked: str | None) -> dict:
    entries = [_single_entry(v) for v in cands]
    search = {
        "candidates": len(cands),
        "rows_tested": _host(0),
        "rows_rule": "",
        "cells_read": _host(0),
        "single_column": entries,
        "pair_search": {"made": False, "why": "", "candidates_taken": [],
                        "candidates_past_cap": [], "pairs_tested": 0},
    }
    result = {"search": search, "identifiers": [], "composite_keys": []}
    if not cands:
        search["rows_rule"] = "no identifier candidate: no row read"
        search["pair_search"]["why"] = "no identifier candidate"
        return result
    available = len(positions) if positions is not None else n_rows
    if blocked is not None or (available is not None and available < 2):
        why = blocked or "not tested: fewer than two rows (the subset's or the file's)"
        search["rows_rule"] = why
        for e in entries:
            e["why"] = why
        search["pair_search"]["why"] = why
        return result

    names = [v.name for v in cands]
    window = max(1, CELL_CAP // len(cands))
    if positions is None:
        start, stop = 0, (window if n_rows is None else min(n_rows, window))
    else:
        start = positions[0]
        stop = min(positions[-1] + 1, start + window)
    columns = {n: array("d") for n in names}
    cells = 0
    j = 0  # the next subset position not yet taken
    for offset, data in _chunks(path, names, start, stop):
        got = len(data[names[0]])
        cells += got * len(names)
        if positions is None:
            for n in names:
                columns[n].extend(_as_double(x) for x in data[n])
            continue
        rows = []
        while j < len(positions) and positions[j] < offset + got:
            if positions[j] >= offset:
                rows.append(positions[j] - offset)
            j += 1
        for n in names:
            col = data[n]
            columns[n].extend(_as_double(col[i]) for i in rows)
    tested = len(columns[names[0]])
    if positions is not None:
        whole = tested == len(positions)
    elif n_rows is not None:
        whole = tested >= n_rows
    else:
        whole = tested < window
    if positions is not None:
        rule = ("every row of the subset" if whole else
                f"the subset's first rows, up to the cap of {CELL_CAP:,} cells read "
                "counted from the subset's first row")
    else:
        rule = ("every row of the file" if whole else
                f"the file's first rows, up to the cap of {CELL_CAP:,} cells read")
    search["rows_tested"] = _host(tested)
    search["rows_rule"] = rule
    search["cells_read"] = _host(cells)
    if tested < 2:
        why = "not tested: fewer than two rows (the subset's or the file's)"
        search["rows_rule"] = why
        for e in entries:
            e["why"] = why
        search["pair_search"]["why"] = why
        return result

    masks: dict[str, bytearray] = {}
    for v, e in zip(cands, entries):
        masks[v.name] = _single_test(v, columns[v.name], e)
        if e["outcome"] == "unique":
            result["identifiers"].append({
                "name": v.name, "rule": RULES["identifier"],
                "rows_tested": _host(tested), "rows_rule": rule,
            })

    pair = search["pair_search"]
    if result["identifiers"]:
        pair["why"] = "a candidate is unique alone: the pair search is not made"
        return result
    pool = [(i, v) for i, (v, e) in enumerate(zip(cands, entries))
            if e["outcome"] == "not unique" and e["coverage"] == EVERY_ROW]
    if len(pool) < 2:
        pair["why"] = ("fewer than two candidates are 'not unique' with a value on every "
                       "row tested: no pair to test")
        return result
    ordered = sorted(pool, key=lambda iv: (0 if whole_number_format(iv[1].fmt) else 1, iv[0]))
    taken = [v for _, v in ordered[:PAIR_CANDIDATE_CAP]]
    past = [v for _, v in ordered[PAIR_CANDIDATE_CAP:]]
    pair["made"] = True
    pair["why"] = (
        f"no candidate is unique alone: every pair of the 'not unique' candidates with "
        f"a value on every row tested, at most {PAIR_CANDIDATE_CAP} candidates, "
        f"whole-number print formats first"
    )
    pair["candidates_taken"] = [v.name for v in taken]
    pair["candidates_past_cap"] = [v.name for v in past]
    caution = _key_caution([v.name for v, e in zip(cands, entries)
                            if e["outcome"] == "unique where present"])
    n_pairs = 0
    for a, b in combinations(taken, 2):
        n_pairs += 1
        both, unique = _pair_test(columns[a.name], masks[a.name], columns[b.name], masks[b.name])
        if unique:
            result["composite_keys"].append({
                "names": [a.name, b.name], "rule": RULES["composite_key"],
                "rows_tested": _host(both), "rows_rule": rule, "caution": caution,
            })
    pair["pairs_tested"] = n_pairs
    return result


def _key_caution(sparse_unique: list[str]) -> str | None:
    """Words for a key found while candidates are "unique where present", else None."""
    if not sparse_unique:
        return None
    if len(sparse_unique) == 1:
        who, verb = sparse_unique[0], "is"
    else:
        who, verb = ", ".join(sparse_unique[:-1]) + " and " + sparse_unique[-1], "are"
    return (f"found while {who} {verb} unique where present (no value on some rows "
            f"tested, so no identifier): on a small file a pair can be unique by chance")


def _single_entry(v: _Var) -> dict:
    return {
        "name": v.name,
        "format": v.fmt,
        "whole_number_format": whole_number_format(v.fmt),
        "outcome": "not tested",
        "why": "",
        "coverage": None,
        "rows_with_value": None,
        "distinct_values": None,
        "rows_system_missing": None,
        "rows_missing_by_code": [],
        "rows_missing_by_range": [],
    }


def _single_test(v: _Var, values: array, entry: dict) -> bytearray:
    """Fill the entry; return a mark per row, 1 where the row has a value."""
    sysmis = 0
    by_value: Counter = Counter()
    by_range: Counter = Counter()
    kept: list = []
    column = bytearray(len(values))
    for row, x in enumerate(values):
        if x != x:  # NaN: system-missing
            sysmis += 1
            continue
        hit = v.declared.hit(x)
        if hit is not None:
            (by_value if hit[0] == "value" else by_range)[hit[1]] += 1
            continue
        kept.append(x)
        column[row] = 1
    entry["coverage"] = EVERY_ROW if len(kept) == len(values) else SOME_ROWS_EMPTY
    entry["rows_with_value"] = _host(len(kept))
    entry["rows_system_missing"] = _host(sysmis)
    entry["rows_missing_by_code"] = [
        {"code": _code(c), "rows": _host(by_value[i])} for i, c in enumerate(v.declared.values)
    ]
    entry["rows_missing_by_range"] = [
        {"range": [_code(lo), _code(hi)], "rows": _host(by_range[i])}
        for i, (lo, hi) in enumerate(v.declared.ranges)
    ]
    if len(kept) < 2:
        entry["outcome"] = "not tested"
        entry["why"] = "fewer than two rows with a value"
        return column
    if any(not float(x).is_integer() for x in kept):
        entry["outcome"] = "not whole numbers"
        entry["why"] = "a value is not a whole number: no identifier, left out of the pair search"
        return column
    distinct = len(set(kept))
    entry["distinct_values"] = _host(distinct)
    if distinct < len(kept):
        entry["outcome"] = "not unique"
        entry["why"] = "a value repeats"
    elif entry["coverage"] == EVERY_ROW:
        entry["outcome"] = "unique"
        entry["why"] = "every value distinct, a value on every row tested"
    else:
        entry["outcome"] = "unique where present"
        entry["why"] = ("every value distinct where present, but no value on some rows "
                        "tested: no identifier, and the pair search is not stopped")
    return column


def _pair_test(a: array, mark_a: bytearray, b: array, mark_b: bytearray) -> tuple[int, bool]:
    """The rows tested, and whether the pair is a key: both columns present on
    every row tested (M1), and the pairs of values all distinct."""
    seen: set = set()
    rows = 0
    for x, y, ma, mb in zip(a, b, mark_a, mark_b):
        rows += 1
        if not (ma and mb):
            return rows, False
        seen.add((x, y))
        if len(seen) < rows:
            return rows, False
    return rows, rows >= 2


# ---------------------------------------------------------------------------
# The rules on a SAV file's declarations
# ---------------------------------------------------------------------------
def _pv_refusal(v: _Var) -> str | None:
    if v.measure != "scale":
        return f"measure {v.measure}, not scale"
    if not v.numeric:
        return "a string"
    if v.real_codes:
        return "value labels on real codes"
    if not says_plausible_value(v.label):
        return "the label does not say PV or PLAUSIBLE VALUE"
    return None


def _jackknife_pairs(variables: list[_Var]) -> list[dict]:
    zones, codes = [], []
    for v in variables:
        if v.measure != "nominal":
            continue
        ws = set(words(v.label))
        if ws & ZONE_WORDS:
            zones.append(v)
        elif ws & REPLICATE_WORDS:
            codes.append(v)
    if not zones and not codes:
        return []

    def entry(z: _Var | None, c: _Var | None, how: str) -> dict:
        return {
            "zone": z.name if z else None,
            "replicate_code": c.name if c else None,
            "rule": RULES["jackknife_pair"],
            "pairing": how,
            "rows_tested": DECLARATIONS_ONLY,
        }

    if len(zones) == 1 and len(codes) == 1:
        return [entry(zones[0], codes[0], "the file's one zone and one replicate code")]

    def rest(v: _Var) -> tuple:
        return tuple(w for w in words(v.label) if w not in PAIRING_WORDS)

    matches = [(z, c) for z in zones for c in codes if rest(z) == rest(c)]
    zone_uses = Counter(z.name for z, _ in matches)
    code_uses = Counter(c.name for _, c in matches)
    out = []
    for z, c in matches:
        how = "labels equal once ZONE, REPLICATE and CODE are taken out"
        if zone_uses[z.name] > 1 or code_uses[c.name] > 1:
            how += "; ambiguous: the zone or the code is in more than one such pair"
        out.append(entry(z, c, how))
    for z in zones:
        if not zone_uses[z.name]:
            out.append(entry(z, None, "no replicate code pairs with this zone"))
    for c in codes:
        if not code_uses[c.name]:
            out.append(entry(None, c, "no zone pairs with this replicate code"))
    return out


def _sav_rules(variables: list[_Var]) -> dict:
    by_name = {v.name: v for v in variables}
    families = numbered_families([v.name for v in variables])
    family_of = {m: fam for fam in families for m in fam["members"]}
    used_patterns: set[int] = set()

    pv_sets = []
    for k, fam in enumerate(families):
        members, left = [], []
        for m in fam["members"]:
            why = _pv_refusal(by_name[m])
            if why is None:
                members.append(m)
            else:
                left.append({"name": m, "why": why})
        if len(members) >= 2:
            used_patterns.add(k)
            pv_sets.append({
                "pattern": fam["pattern"], "members": members,
                "n_members": _host(len(members)), "left_out": left,
                "rule": RULES["plausible_value_set"], "rows_tested": DECLARATIONS_ONLY,
            })

    derived, weights = [], []
    for v in variables:
        if not names_a_weight(v.label):
            continue
        if says_weight_derived(v.label):
            derived.append({
                "name": v.name, "label": v.label, "measure": v.measure,
                "rule": RULES["weight_derived"], "rows_tested": DECLARATIONS_ONLY,
            })
        elif v.measure == "scale" and v.numeric and not v.real_codes:
            weights.append(v)

    family_index = {id(fam): k for k, fam in enumerate(families)}
    in_family: dict[int, list[_Var]] = {}
    for v in weights:
        fam = family_of.get(v.name)
        if fam is not None:
            in_family.setdefault(family_index[id(fam)], []).append(v)
    replicate_sets, in_set, why_not = [], set(), {}
    for k, members in in_family.items():
        fam = families[k]
        index_order = {m: i for i, m in enumerate(fam["members"])}
        members.sort(key=lambda v: index_order[v.name])
        groups: dict[str, list[_Var]] = {}
        for v in members:
            groups.setdefault(label_apart_from_number(v.label), []).append(v)
        for group in groups.values():
            if len(group) >= 2:
                used_patterns.add(k)
                in_set.update(v.name for v in group)
                replicate_sets.append({
                    "pattern": fam["pattern"], "members": [v.name for v in group],
                    "n_members": _host(len(group)), "rule": RULES["replicate_set"],
                    "rows_tested": DECLARATIONS_ONLY,
                })
            else:
                why_not[group[0].name] = (
                    "the only weight of its numbered family" if len(members) == 1 else
                    "its label differs from the other weights of its numbered family "
                    "apart from their number"
                )
    weight_records = []
    for v in weights:
        if v.name in in_set:
            continue
        fam = family_of.get(v.name)
        weight_records.append({
            "name": v.name, "label": v.label, "rule": RULES["weight"],
            "rows_tested": DECLARATIONS_ONLY,
            "in_numbered_family": fam["pattern"] if fam else None,
            "why_not_in_a_replicate_set": why_not.get(v.name) if fam else None,
        })

    others = [
        {
            "pattern": fam["pattern"], "members": fam["members"],
            "n_members": _host(len(fam["members"])), "rule": RULES["numbered_family"],
            "rows_tested": DECLARATIONS_ONLY,
        }
        for k, fam in enumerate(families) if k not in used_patterns
    ]
    return {
        "families": families,
        "weights": weight_records,
        "weight_derived": derived,
        "replicate_sets": replicate_sets,
        "jackknife_pairs": _jackknife_pairs(variables),
        "plausible_value_sets": pv_sets,
        "other_numbered_sets": others,
    }


def _identifier_candidates(variables: list[_Var]) -> list[_Var]:
    return [v for v in variables if v.measure == "nominal" and v.numeric and not v.real_codes]


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def file_kind(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    return suffix or "none"


def _is_archive(kind: str) -> bool:
    return kind in ARCHIVE_KINDS or bool(_SPLIT_ARCHIVE_PART.match(kind))


def _listed(path: Path, kind: str) -> dict:
    why = ("an archive: never opened" if _is_archive(kind) else
           "a kind this reader does not read (it reads SAV, ZSAV and a CSV's header): "
           "listed by kind, size and name only")
    return {"path": str(path), "kind": kind, "read": False, "why_not_read": why,
            "bytes": path.stat().st_size}


def _describe_sav(path: Path, kind: str, subset: tuple[str, str] | None) -> tuple[dict, dict]:
    meta = _read_meta(path)
    variables = _sav_variables(meta)
    by_name = {v.name: v for v in variables}
    n_rows = meta.number_rows if isinstance(meta.number_rows, int) and meta.number_rows >= 0 else None
    positions: array | None = None
    blocked: str | None = None
    subset_record = None
    if subset is not None:
        column, value = subset
        var = by_name.get(column)
        if var is None:
            blocked = "not tested: the subset's column is not in this file"
            subset_record = {"column": column, "value": value,
                             "status": "the column is not in this file: no row check is made",
                             "rows_in_subset": None}
        else:
            positions, status, seen = _subset_rows(path, var, value, n_rows)
            if n_rows is None and status == "applied":
                n_rows = seen
            subset_record = {"column": column, "value": value, "status": status,
                             "rows_in_subset": _host(len(positions))}
    cands = _identifier_candidates(variables)
    ident = _identifier_search(path, cands, positions, n_rows, blocked)
    rules = _sav_rules(variables)
    record = {
        "path": str(path), "kind": kind, "read": True, "bytes": path.stat().st_size,
        "encoding": getattr(meta, "file_encoding", None),
        "rows_in_file": _host(n_rows) if n_rows is not None else None,
        "subset": subset_record,
        "variables": [_variable_record(v) for v in variables],
        "candidates": {
            "identifier_search": ident["search"],
            "identifiers": ident["identifiers"],
            "composite_keys": ident["composite_keys"],
            "weights": rules["weights"],
            "weight_derived": rules["weight_derived"],
            "replicate_sets": rules["replicate_sets"],
            "jackknife_pairs": rules["jackknife_pairs"],
            "plausible_value_sets": rules["plausible_value_sets"],
            "other_numbered_sets": rules["other_numbered_sets"],
        },
    }
    counts = {
        "columns": len(variables),
        "families": rules["families"],
        "kinds_found": {
            "identifier": len(ident["identifiers"]),
            "composite_key": len(ident["composite_keys"]),
            "weight": len(rules["weights"]),
            "weight_derived": len(rules["weight_derived"]),
            "replicate_set": len(rules["replicate_sets"]),
            "jackknife_pair": sum(1 for p in rules["jackknife_pairs"]
                                  if p["zone"] and p["replicate_code"]),
            "plausible_value_set": len(rules["plausible_value_sets"]),
            "other_numbered_set": len(rules["other_numbered_sets"]),
        },
    }
    return record, counts


def _read_csv_header(path: Path) -> tuple[list[str], str, str]:
    with open(path, "rb") as handle:
        raw = handle.readline(CSV_HEADER_BYTE_CAP)
    if len(raw) >= CSV_HEADER_BYTE_CAP and not raw.endswith(b"\n"):
        raise ReaderError(f"the header line is longer than {CSV_HEADER_BYTE_CAP:,} bytes")
    text, encoding = "", "utf-8"
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    line = text.rstrip("\r\n")
    try:
        delimiter = csv.Sniffer().sniff(line, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    names = next(csv.reader([line], delimiter=delimiter)) if line else []
    return names, ("utf-8" if encoding == "utf-8-sig" else encoding), delimiter


def _describe_csv(path: Path, kind: str, subset: tuple[str, str] | None) -> tuple[dict, dict]:
    names, encoding, delimiter = _read_csv_header(path)
    families = numbered_families(names)
    sets = [
        {"pattern": fam["pattern"], "members": fam["members"],
         "n_members": _host(len(fam["members"])), "rule": RULES["numbered_family"],
         "status": "by name only"}
        for fam in families
    ]
    named_like = [
        {"kind": "weight", "pattern": NAMED_LIKE_PATTERNS["weight"],
         "names": [n for n in names if named_like_weight(n)], "status": NOT_ESTABLISHED},
        {"kind": "identifier", "pattern": NAMED_LIKE_PATTERNS["identifier"],
         "names": [n for n in names if named_like_identifier(n)], "status": NOT_ESTABLISHED},
        {"kind": "plausible_value", "pattern": NAMED_LIKE_PATTERNS["plausible_value"],
         "names": [n for n in names if named_like_plausible_value(n)], "status": NOT_ESTABLISHED},
    ]
    subset_record = None
    if subset is not None:
        subset_record = {"column": subset[0], "value": subset[1],
                         "status": "not applied: no CSV row is read", "rows_in_subset": None}
    record = {
        "path": str(path), "kind": kind, "read": True, "bytes": path.stat().st_size,
        "encoding": encoding, "delimiter": delimiter, "rows_in_file": "not counted",
        "subset": subset_record,
        "variables": [
            {"name": n, "label": NOT_DECLARED, "measure": NOT_DECLARED, "type": NOT_DECLARED,
             "value_labels": NOT_DECLARED, "declared_missing": NOT_DECLARED}
            for n in names
        ],
        "candidates": {
            "identifiers": NOT_ESTABLISHED,
            "numbered_sets_by_name": sets,
            "named_like": named_like,
        },
    }
    counts = {
        "columns": len(names),
        "families": families,
        "kinds_found": {
            "numbered_set_by_name": len(sets),
            "named_like_weight": len(named_like[0]["names"]),
            "named_like_identifier": len(named_like[1]["names"]),
            "named_like_plausible_value": len(named_like[2]["names"]),
        },
    }
    return record, counts


def _family_sizes(families: list[dict]) -> list[list[int]]:
    sizes = Counter(len(f["members"]) for f in families)
    return [[size, sizes[size]] for size in sorted(sizes)]


def _limits() -> list[str]:
    return [
        "Kinds: SAV and ZSAV are read (declarations, and rows for the identifier tests); "
        "a CSV's header line only; DTA, SAS7BDAT, POR, XPT, syntax files, spreadsheets, "
        "PDF, archives and every other kind are listed by kind, size and name and never opened.",
        "A CSV declares nothing: its labels, measures, types, missing codes and value labels "
        "are 'not declared', its rows 'not counted', its identifiers 'not established'; a "
        "name that looks like a weight, an identifier or a plausible value is 'named like', "
        "not established.",
        "Measures are taken as declared: a variable whose measure is unknown or ordinal is never "
        "an identifier candidate, a weight, a member of a plausible-value or replicate set, a zone "
        "or a replicate code (those rules need nominal or scale); it can still be reported "
        "weight-derived (that rule reads any measure) and be a member of an other numbered set "
        "(named by its name alone). A producer that declares every numeric variable scale, or "
        "none, defeats the rules.",
        "Label words are English and matched as whole words (runs of letters); a label in "
        "another language, or one that names a weight in other words, is not read.",
        "Codes labelled like missing but not declared missing are reported on their own list "
        "and are not used by any rule: such a code counts as a real code.",
        "Identifiers: numeric candidates only (a string identifier is not searched); an "
        "identifier needs a value on every row tested, and a candidate unique only where it "
        "has a value is 'unique where present', no identifier: so an identifier with any gap, "
        "even a true one whose declared missing code sits on a few rows, is 'unique where "
        "present' (its declared codes still left out of the test), and the pair search may then "
        "report a key that is unique only by chance on a small file (such a key's caution names "
        "the candidate); any pair key found on a small file can be unique by chance, whether or "
        "not a candidate is 'unique where present', and caution marks only the case with such a "
        "candidate; pairs only when no candidate is unique, of candidates with a value on "
        "every row tested; keys of three columns and labelled grouping codes are not searched; "
        "a continuous variable declared nominal whose values are whole numbers can be unique by "
        "chance and be called an identifier, and then no pair is searched (its print format is "
        "shown beside it).",
        f"Caps: the identifier tests read at most {CELL_CAP:,} cells per file (past it, the "
        f"first rows: the subset's, or the file's when there is no subset) and the pair search "
        f"takes at most {PAIR_CANDIDATE_CAP} "
        "candidates; a candidate not tested is listed as such, and 'not tested' for a true "
        "identifier counts as a false negative.",
        "The reader decides nothing about an analysis: which weight a paper uses, and how "
        "replicates combine (Fay's factor, the jackknife's formula), are for the documentation.",
        "host_only marks set sizes, row counts and distinct-value counts; set members are shown "
        "by name, so a set's size can still be counted from them: part 4's passage check, not "
        "the mark, guards against a circular count.",
    ]


def _own_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def describe(files: Sequence[str], subset: tuple[str, str] | None = None,
             counts_only: bool = False) -> dict:
    """The reader's output for the files named, as a dict (nothing is written)."""
    paths = [Path(f) for f in files]
    for path in paths:
        if not path.is_file():
            raise ReaderError(f"not a file: {path}")
    sha = _own_sha256()
    records = []
    for position, path in enumerate(paths, start=1):
        kind = file_kind(path)
        if kind not in READ_KINDS:
            record = _listed(path, kind)
            if counts_only:
                record = {"file": f"file {position}", **{k: v for k, v in record.items() if k != "path"}}
            records.append(record)
            continue
        try:
            if READ_KINDS[kind] == "csv":
                record, counts = _describe_csv(path, kind, subset)
            else:
                record, counts = _describe_sav(path, kind, subset)
        except ReaderError as exc:
            record, counts = None, None
            error = str(exc) if not counts_only else type(exc).__name__
        except Exception as exc:  # a file pyreadstat cannot parse
            record, counts = None, None
            error = (f"{type(exc).__name__}: {str(exc)[:300]}" if not counts_only
                     else type(exc).__name__)
        if record is None:
            base = {"kind": kind, "read": True, "bytes": path.stat().st_size, "read_error": error}
            records.append({"file": f"file {position}", **base} if counts_only
                           else {"path": str(path), **base})
            continue
        if counts_only:
            records.append({
                "file": f"file {position}", "kind": kind, "read": True,
                "bytes": record["bytes"], "columns": counts["columns"],
                "numbered_families": {"count": len(counts["families"]),
                                      "sizes": _host(_family_sizes(counts["families"]))},
                "kinds_found": counts["kinds_found"],
            })
        else:
            records.append(record)
    if counts_only:
        call: dict = {"n_files": len(paths), "subset_given": subset is not None, "counts_only": True}
    else:
        call = {"files": [str(f) for f in files],
                "subset": ({"column": subset[0], "value": subset[1]} if subset else None),
                "counts_only": False}
    return {
        "schema": SCHEMA,
        "reader": {"module": MODULE_PATH, "sha256": sha},
        "mode": "counts-only" if counts_only else "full",
        "call": call,
        "caps": {
            "cells_read_per_file": CELL_CAP,
            "pair_candidates": PAIR_CANDIDATE_CAP,
            "pairs": PAIR_CANDIDATE_CAP * (PAIR_CANDIDATE_CAP - 1) // 2,
            "chunk_cells": CHUNK_CELLS,
            "csv_header_bytes": CSV_HEADER_BYTE_CAP,
        },
        "limits": _limits(),
        "files": records,
    }


def output_name(sha256: str, files: Sequence[str], subset: tuple[str, str] | None,
                counts_only: bool) -> str:
    call = json.dumps({"reader": sha256, "files": [str(f) for f in files],
                       "subset": list(subset) if subset else None,
                       "counts_only": bool(counts_only)}, sort_keys=True)
    return f"dataset_reader_{hashlib.sha256(call.encode('utf-8')).hexdigest()[:12]}.json"


def _as_named(path: Path) -> Path:
    """The path as named: absolute, with "." and ".." taken out, no link resolved."""
    return Path(os.path.normpath(path.absolute()))


def check_out(out: Path, files: Sequence[str]) -> None:
    """Refuse an --out folder on the line of a named file's folder.

    Each path is compared both as named (absolute, no link resolved) and
    resolved, so that a dataset folder that is a link keeps ``data/`` and
    ``data/raw/`` protected. Each named file gives three folders: the folder of
    the name as given, that folder resolved (a link's own folder), and the
    folder of the file it resolves to. ``--out``, as named and resolved, is
    refused when it is one of them, lies inside one, or holds one at any depth
    (an ancestor of a data folder, such as ``data/raw/``).
    """
    if out.resolve().exists() and not out.resolve().is_dir():
        raise ReaderError(f"--out is not a folder: {out}")
    targets = (_as_named(out), out.resolve())
    for f in files:
        given = _as_named(Path(f))
        folders = (given.parent, given.parent.resolve(), given.resolve().parent)
        for target in targets:
            for folder in folders:
                if target == folder or folder in target.parents:
                    raise ReaderError(f"--out lies in the folder of a file it reads: {out}")
                if target in folder.parents:
                    raise ReaderError(f"--out holds the folder of a file it reads: {out}")


def write_output(output: dict, out: Path, files: Sequence[str],
                 subset: tuple[str, str] | None, counts_only: bool) -> Path:
    check_out(out, files)
    out.mkdir(parents=True, exist_ok=True)
    path = out / output_name(output["reader"]["sha256"], files, subset, counts_only)
    text = json.dumps(output, indent=1, ensure_ascii=False) + "\n"
    try:
        with open(path, "x", encoding="utf-8") as handle:
            handle.write(text)
    except FileExistsError:
        raise ReaderError(f"the output exists and is not overwritten: {path}") from None
    return path


def _parse_subset(text: str) -> tuple[str, str]:
    column, sep, value = text.partition("=")
    if not sep or not column:
        raise ReaderError("--subset takes <column>=<value>")
    return column, value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.dataset_reader",
        description="Describe the named data files in one JSON (US$0: no model call).",
    )
    parser.add_argument("--files", nargs="+", required=True, help="the files to read, named one by one")
    parser.add_argument("--subset", default=None, help="<column>=<value>: the rows for the identifier tests")
    parser.add_argument("--counts-only", action="store_true", help="write counts only: no name, label or path")
    parser.add_argument("--out", required=True, help="the folder the JSON is written into")
    args = parser.parse_args(argv)
    try:
        subset = _parse_subset(args.subset) if args.subset is not None else None
        check_out(Path(args.out), args.files)
        output = describe(args.files, subset=subset, counts_only=args.counts_only)
        path = write_output(output, Path(args.out), args.files, subset, args.counts_only)
    except ReaderError as exc:
        print(f"dataset_reader: {exc}", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
