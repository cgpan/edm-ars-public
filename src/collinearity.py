"""A rank-deficient design matrix is data, not a crash (Phase 1b §4).

The x4college run died with "rank-deficient design matrix" inside the
Analyst's generated code, and the Writer then produced 9,194 words about a
crash. The collinearity was knowable from the engineered matrix before any
model was fit.

The rule is pre-specified here, not invented per run, and applied in this
order (Phase 1j batch 39 wrote it down as the code does it):

  * a constant column is empty and goes;
  * of a pair of predictors with |r| >= 0.999, the earlier in the file goes,
    unless it is protected, and then the other goes;
  * with an intercept, the columns are taken in file order, protected ones
    first, and a column goes when it adds nothing to the ones taken before
    it, at most RANK_TOLERANCE of its spread left unexplained (the analysis
    engine's own rule, full_rank_covariates): on a dummy
    group kept with every level, its last level, which becomes the
    reference; on any other exact combination, the column that completes it;
  * then, one column at a time, the unprotected column with the largest VIF
    above 100 goes, and the VIFs are computed again on what is left;
  * protected columns (the treatment, the outcome, the group variable) are
    never dropped: one that adds nothing, or that is over the VIF limit, is
    kept and named in kept_protected.

Every drop is recorded with the statistic that justified it, so the Methods
section can say what was done and why.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional

#: Correlation at which two columns are the same variable.
PERFECT_R = 0.999

#: Variance inflation above which a column is not separately estimable.
VIF_LIMIT = 100.0

#: The rule as every report states it (Phase 1j batch 39: the text said "the
#: later of a pair" while the code drops the earlier, and "a column with VIF >
#: 100", which read as every such column at once).
RULE_TEXT = (
    "drop a constant column; of a pair with |r| >= " + str(PERFECT_R)
    + ", drop the earlier in the file unless it is protected, else the other; "
    "with an intercept and the columns in file order, protected ones first, "
    "drop a column that adds no rank to those before it (the last level of a "
    "dummy group kept with every level becomes its reference); "
    "then, one column at a time, drop the unprotected column with the largest "
    "VIF above " + str(VIF_LIMIT) + ", computing the VIFs again after each "
    "drop; protected columns are never dropped"
)

#: A column adds no rank when the part of it that the intercept and the
#: columns taken before it do not explain is at most this share of its own
#: spread (its centred length): a VIF of 1e10 or more. An exact dummy level
#: leaves a share of about 1e-15 (3.1e-12 at most on the 53 recorded designs);
#: the smallest share a kept column had there is 0.352. The second look at
#: batch 39 found that a tolerance of 1e-8 left a band neither step caught: a
#: near-exact combination with a share just above it (up to about 1.6e-7, a
#: VIF near 4e13) was kept by the walk and missed by the VIF step, whose
#: pseudo-inverse cannot judge VIFs that large. At 1e-5 that band is the
#: walk's, and no drop on the recorded designs changes.
RANK_TOLERANCE = 1e-5


@dataclass
class CollinearityReport:
    n_rows: int = 0
    n_columns_in: int = 0
    n_columns_out: int = 0
    rank: int = 0
    condition_number: float = 0.0
    dropped: list[dict[str, Any]] = field(default_factory=list)
    kept_protected: list[str] = field(default_factory=list)
    #: Phase 1i K3: the frame this report describes, its columns, and the
    #: reference level chosen for every reference-coded categorical group.
    frame: str = ""
    columns_in: list[str] = field(default_factory=list)
    columns_out: list[str] = field(default_factory=list)
    n_rows_at_reference_level: dict[str, int] = field(default_factory=dict)
    reference_levels: dict[str, dict[str, Any]] = field(default_factory=dict)
    dependent_columns: list[str] = field(default_factory=list)
    schema: str = "collinearity-report"
    #: True when the report's rank is below its own column count. Stored (not
    #: a property) because the reference-coding pass can repair a frame down
    #: to a full-rank subset and still want the flag explicit in the record.
    rank_deficient: bool = False
    #: Phase 1j batch 43: where in the run this guard ran ("before the
    #: analysis", "revision cycle 1, after the DataEngineer"), and a summary
    #: of each earlier run of the guard in the same folder, oldest first.
    where: str = ""
    earlier: list[dict[str, Any]] = field(default_factory=list)
    #: Phase 1j batch 43 (its second look): the sha256 of each design file
    #: as the guard left it, so that a run of the guard on files it has
    #: already guarded keeps this record (design_unchanged).
    design_sha256: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "where": self.where,
            "earlier": self.earlier,
            "design_sha256": self.design_sha256,
            "frame": self.frame,
            "n_rows": self.n_rows,
            "n_columns_in": self.n_columns_in,
            "n_columns_out": self.n_columns_out,
            "columns_in": self.columns_in,
            "columns_out": self.columns_out,
            "rank": self.rank,
            "condition_number": self.condition_number,
            "rank_deficient": self.rank_deficient,
            "dependent_columns": self.dependent_columns,
            "reference_levels": self.reference_levels,
            "dropped": self.dropped,
            "kept_protected": self.kept_protected,
            "rule": RULE_TEXT,
        }


#: A boolean as a CSV holds it: pandas writes a bool column as the words True
#: and False.
_BOOLEAN_WORDS = {"true": 1.0, "false": 0.0}


def _cell_number(value: Any) -> float:
    """One cell of a frame as a number.

    An empty cell is 0 and so is a cell that is no number, as before. The
    words True and False are 1 and 0 (2026-11-17): they were read as "no
    number", so a frame whose indicator columns were written as booleans had
    every one of them read as a column of zeros. In dev round 103 the guard
    dropped all sixteen sex, race, locale and school-control indicators of
    ho_itr_apmath_college as "constant column" (collinearity_report.json).
    """
    try:
        return float(value) if value not in (None, "") else 0.0
    except (TypeError, ValueError):
        # The comparison above is inside the try, as it was: a cell such as
        # pandas' NA refuses it, and such a cell is 0 too.
        try:
            return _BOOLEAN_WORDS.get(str(value).strip().lower(), 0.0)
        except Exception:  # noqa: BLE001 - a cell that cannot even be spelled is no number
            return 0.0


def _numeric_matrix(rows: list[dict[str, Any]], columns: list[str]):
    import numpy as np

    matrix = np.zeros((len(rows), len(columns)), dtype=float)
    for i, row in enumerate(rows):
        for j, column in enumerate(columns):
            matrix[i, j] = _cell_number(row.get(column))
    return matrix


def _rank_walk(matrix: Any, names: list[str]) -> tuple[list[str], list[tuple[str, float, bool]]]:
    """Which columns add rank to an intercept and the columns before them.

    Columns in the given order: a column is kept when the part of it the
    kept ones (and the intercept) do not explain is above RANK_TOLERANCE of
    its centred length, found by projecting it out twice (Gram-Schmidt with
    one re-orthogonalisation): one projection per column, where the engine's
    full_rank_covariates takes the rank of the whole matrix again for each
    (the whole guard took 10 s on 30,000 rows and 200 columns with 20 exact
    groups). Returns the kept names and, for the rest, (name, share, full):
    ``full`` is True when the columns kept already span every row, so that
    nothing could add rank (a design with no more rows than columns).
    """
    import numpy as np

    n_rows = matrix.shape[0]
    basis = np.zeros((n_rows, len(names) + 1))
    basis[:, 0] = 1.0 / np.sqrt(n_rows)
    size = 1
    kept: list[str] = []
    adds_nothing: list[tuple[str, float, bool]] = []
    for index, name in enumerate(names):
        values = np.nan_to_num(np.asarray(matrix[:, index], dtype=float))
        spread = float(np.linalg.norm(values - values.mean()))
        if spread == 0.0:
            adds_nothing.append((name, 0.0, size >= n_rows))
            continue
        rest = values.copy()
        for _ in range(2):
            span = basis[:, :size]
            rest -= span @ (span.T @ rest)
        share = float(np.linalg.norm(rest)) / spread
        if share <= RANK_TOLERANCE or size >= n_rows:
            adds_nothing.append((name, share, size >= n_rows))
            continue
        basis[:, size] = rest / float(np.linalg.norm(rest))
        size += 1
        kept.append(name)
    return kept, adds_nothing


def analyse(
    rows: list[dict[str, Any]],
    columns: list[str],
    *,
    protected: tuple[str, ...] = (),
) -> tuple[list[str], CollinearityReport]:
    """The columns that can be estimated together, and why the rest went."""
    import numpy as np

    report = CollinearityReport(n_rows=len(rows), n_columns_in=len(columns))
    if not rows or not columns:
        report.n_columns_out = len(columns)
        return list(columns), report

    matrix = _numeric_matrix(rows, columns)
    report.rank = int(np.linalg.matrix_rank(matrix))
    # The numbers are read once; each pass below takes the columns it needs
    # from this matrix (the batch's review: rebuilding it in Python on every
    # pass took 27 s on a design of 30,000 rows and 200 columns). A name that
    # stands twice in the header is read at its first place, as before.
    full = matrix
    position: dict[str, int] = {}
    for index, column in enumerate(columns):
        position.setdefault(column, index)

    def columns_of(names: list[str]):
        return full[:, [position[name] for name in names]]

    keep = list(columns)

    def drop(target: list[str], name: str, reason: str, statistic: float) -> None:
        if name in target:
            target.remove(name)
            report.dropped.append(
                {"column": name, "reason": reason, "statistic": round(statistic, 6)}
            )

    # A constant column is not collinear, it is empty: drop it.
    for column in list(keep):
        if column in protected:
            continue
        values = full[:, position[column]]
        if float(np.nanstd(values)) == 0.0:
            drop(keep, column, "constant column", 0.0)

    # Perfectly correlated pairs.
    changed = True
    while changed and len(keep) > 1:
        changed = False
        live = [c for c in columns if c in keep]
        if len(live) < 2:
            break
        matrix = columns_of(live)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(matrix, rowvar=False)
        corr = np.nan_to_num(corr)
        for a in range(len(live)):
            for b in range(a + 1, len(live)):
                if abs(corr[a, b]) < PERFECT_R:
                    continue
                name_a, name_b = live[a], live[b]
                if name_a in protected and name_b in protected:
                    report.kept_protected.extend([name_a, name_b])
                    continue
                victim = name_b if name_a in protected else name_a
                if victim not in protected:
                    drop(keep, victim, f"|r| with {name_a if victim == name_b else name_b}", float(corr[a, b]))
                    changed = True
                    break
            if changed:
                break

    # The rank walk (Phase 1j batch 39, second part). The VIF step below sees
    # a dummy group kept with every level only when roundoff leaves the
    # group's near-zero eigenvalue positive (5 of 15 such groups in the six
    # replayed designs, the batch's review); otherwise nothing is dropped and
    # the Analyst's unpenalised fits meet the trap. The engine's own rule
    # closes it, before the VIF step so that no roundoff VIF is recorded:
    # with an intercept, columns in file order, protected ones first, a
    # column that adds nothing to those before it goes (a protected one is
    # kept and named).
    live = [c for c in columns if c in keep]
    walk = [c for c in live if c in protected] + [c for c in live if c not in protected]
    if walk:
        _added, adds_nothing = _rank_walk(columns_of(walk), walk)
        for name, share, spanned in adds_nothing:
            if name in protected:
                report.kept_protected.append(name)
                continue
            recorded = len(report.dropped)
            drop(
                keep,
                name,
                "adds no rank to the intercept and the columns before it ("
                + (
                    "the design has no more rows than columns"
                    if spanned
                    else "the reference level of its dummy group, or a "
                    "combination of the columns before it, exact or within "
                    + str(RANK_TOLERANCE) + " of its spread"
                )
                + ")",
                share,
            )
            # The statistic is rounded to six places like every other; the
            # share itself, unrounded, says how near exact the combination
            # was (the second look: 1e-15 and 1e-8 both print 0.0).
            if len(report.dropped) > recorded:
                report.dropped[-1]["share_unexplained"] = float("%.3g" % share)

    # Variance inflation, on what survived, one column at a time (Phase 1j
    # batch 39). The old loop computed every VIF once and then dropped every
    # column above the limit by its index in a list it rebuilt after each drop:
    # an index could run off the end (the crash, "list index out of range", in 6
    # recorded runs) or name another column (a silent wrong drop, recorded with
    # the VIF of the column it should have dropped). It also dropped several
    # levels of one dummy set kept with every level, where dropping one breaks
    # the trap. Now the worst unprotected column goes, the VIFs are computed
    # again, and the loop stops when none is above the limit.
    while True:
        live = [c for c in columns if c in keep]
        if len(live) < 2:
            break
        matrix = columns_of(live)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.nan_to_num(np.corrcoef(matrix, rowvar=False))
        try:
            inv = np.linalg.pinv(corr)
            vifs = [float(inv[i, i]) for i in range(len(live))]
        except Exception:  # noqa: BLE001
            break
        over = [i for i in range(len(live)) if vifs[i] > VIF_LIMIT]
        if not over:
            break
        for i in over:
            if live[i] in protected:
                report.kept_protected.append(live[i])
        candidates = [i for i in over if live[i] not in protected]
        if not candidates:
            break
        worst = max(candidates, key=lambda i: vifs[i])
        drop(keep, live[worst], "VIF", vifs[worst])

    report.n_columns_out = len(keep)
    report.rank_deficient = report.rank < len(columns)
    if len(keep) > 1:
        matrix = columns_of([c for c in columns if c in keep])
        try:
            report.condition_number = float(np.linalg.cond(matrix))
        except Exception:  # noqa: BLE001
            report.condition_number = float("inf")
    report.kept_protected = sorted(set(report.kept_protected))
    return keep, report


# ---------------------------------------------------------------------------
# PHASE1I K3: reference-coded, full-column-rank designs for causal estimators
# ---------------------------------------------------------------------------
#
# The encoding kept every level of every categorical and the estimators add an
# intercept, so every causal design matrix was rank-deficient (x4college: rank
# 34 of 40; x1mtheff_itr: 21 of 26; ho_cau and ho_itr: 34 of 36). Penalised
# models do not mind; unpenalised ones (regression adjustment, the forest's BLP
# regression, the refuters) return arbitrary coefficients and standard errors.
# collinearity_report.json reported rank_deficient: true but read a stale frame
# and nothing acted on it.
#
# The rule is pre-specified here: one reference level per categorical dummy
# group (the most frequent level in train, ties broken by name), the reference
# level recorded so Methods can name it, constant columns dropped with the
# statistic that justified it (the Phase 1b rule), and the result required to
# have full column rank. The report describes the frame the estimator actually
# receives, because this pass runs on train_X.csv/test_X.csv before the
# analysis frame is built.

#: Spec keys whose values name the variables a causal study declares. Their
#: one-hot columns are grouped by the variable name (var + "_" prefix).
_SPEC_VARIABLE_KEYS: tuple[str, ...] = (
    "adjustment_set",
    "adjustment_covariates",
    "sensitivity_adjustment_set",
    "rule_covariates",
    "heterogeneity_subgroups",
    "subgroup_of_interest_for_m5",
    "predictor_set",
)


def _read_design(path: str) -> tuple[list[str], list[dict[str, str]]]:
    import csv

    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _float_column(rows: list[dict[str, str]], column: str) -> Any:
    import numpy as np

    values = np.zeros(len(rows), dtype=float)
    for index, row in enumerate(rows):
        values[index] = _cell_number(row.get(column))
    return values


def _declared_variable_names(spec: dict | None) -> list[str]:
    """Variable names a causal spec declares, in a deterministic order."""
    if not isinstance(spec, dict):
        return []
    names: list[str] = []
    for key in _SPEC_VARIABLE_KEYS:
        value = spec.get(key)
        # A malformed spec may spell a list-valued key as one string; iterating
        # that string character-wise would invent one-letter "variables".
        items = [value] if isinstance(value, str) else (value or [])
        for item in items:
            name = item.get("variable") if isinstance(item, dict) else item
            if name and len(str(name)) > 1:
                names.append(str(name))
    treatment = spec.get("treatment")
    if isinstance(treatment, dict) and treatment.get("variable"):
        names.append(str(treatment["variable"]))
    if spec.get("group_variable"):
        names.append(str(spec["group_variable"]))
    # Longest first so "X1MTHEFF" never claims columns a longer declared name
    # owns.
    return sorted(set(names), key=lambda value: (-len(value), value))


def _is_binary(values: Any) -> bool:
    import numpy as np

    unique = np.unique(np.round(values, 6))
    return bool(len(unique) <= 2 and set(float(v) for v in unique) <= {0.0, 1.0})


def _categorical_groups(
    columns: list[str],
    rows: list[dict[str, str]],
    spec: dict | None,
    protected: tuple[str, ...],
) -> dict[str, list[str]]:
    """Group one-hot columns by the variable that owns them.

    Declared spec variables are matched by name/prefix first. Any remaining
    binary columns that share a prefix with at least one other binary column
    (the generated-code shape X1SEX_0/X1SEX_1) are grouped generically, so an
    undeclared encoding is still reference-coded. Protected columns (the
    treatment, the outcome, the group variable) are never part of a group.
    """
    claimed: set[str] = set()
    groups: dict[str, list[str]] = {}
    for variable in _declared_variable_names(spec):
        members = [
            column
            for column in columns
            if column not in protected
            and column not in claimed
            and (column == variable or column.startswith(variable + "_"))
        ]
        if len(members) < 2:
            continue
        # A declared variable that appears as several columns IS the one-hot
        # encoding (the contract keeps continuous variables in one column:
        # causal_data_contract check 3). Do not require exact 0/1 values here:
        # the DataEngineer's imputer leaves fractional values in some dummies
        # (x4college train_X: X1PAREDU dummies carry 1,977 distinct values), and
        # that is exactly the encoding whose redundancy must go.
        groups[variable] = sorted(members)
        claimed.update(members)
    # Generic fallback for binary groups nobody declared.
    remaining = [
        column
        for column in columns
        if column not in protected and column not in claimed and "_" in column
    ]
    by_prefix: dict[str, list[str]] = {}
    for column in remaining:
        prefix = column.rsplit("_", 1)[0]
        by_prefix.setdefault(prefix, []).append(column)
    for prefix in sorted(by_prefix):
        members = sorted(by_prefix[prefix])
        if len(members) < 2:
            continue
        values = [_float_column(rows, column) for column in members]
        if not all(_is_binary(value) for value in values):
            continue
        groups[prefix] = members
    return groups


def _rank_and_dependent(
    rows: list[dict[str, str]], columns: list[str]
) -> tuple[int, list[str]]:
    """Rank of the numeric design and the columns that add nothing to it."""
    import numpy as np

    if not columns:
        return 0, []
    matrix = np.column_stack([_float_column(rows, column) for column in columns])
    matrix = np.nan_to_num(matrix)
    rank = int(np.linalg.matrix_rank(matrix))
    if rank == len(columns):
        return rank, []
    dependent: list[str] = []
    basis: list[int] = []
    current_rank = 0
    for index in range(len(columns)):
        candidate = basis + [index]
        candidate_rank = int(np.linalg.matrix_rank(matrix[:, candidate]))
        if candidate_rank > current_rank:
            basis = candidate
            current_rank = candidate_rank
        else:
            dependent.append(columns[index])
    return rank, dependent


#: The record of check_design_rank, in the run's folder. A file of its own:
#: collinearity_report.json is written again by the guard before the analysis.
DESIGN_RANK_CHECK_FILE = "design_rank_check.json"


def check_design_rank(
    output_dir: str,
    *,
    spec: dict | None = None,
    design_file: str = "train_X.csv",
    protected: tuple[str, ...] = (),
) -> Optional[dict[str, Any]]:
    """Check, and record, that a causal design has full rank with an intercept.

    The trial of 2026-11-18. The host's step after the data stage of a causal
    run is this check. It rewrites no file and it chooses no reference level.

    What it asks is what the unpenalised estimators need. The analysis engine
    and the regression adjustment add an intercept and set one level of every
    COMPLETE dummy group aside themselves (a group is complete when its
    columns hold values between 0 and 1 and add up to one in every row). What
    is left must have full column rank, or an unpenalised estimator has no
    unique solution. So: one level of each complete group is set aside here
    too (which one does not change the rank), an intercept is added, and the
    rank is taken.

    Where it and the estimators can differ (the batch's review, on built
    designs; none of this is in a recorded design): the regression adjustment
    groups columns by the text before the FIRST underscore, so with variable
    names that hold an underscore it can miss a complete group this check
    sees, and refuse a design this check passes (the helper's defect, listed).
    A design this check sends back the engine may still accept, because it
    drops any column that does not raise the rank. And a column name that
    stands twice in the header is read here as one column twice.

    A group in which some rows add up to something else is not complete: the
    students with no level set are a category of their own, the group is not
    collinear with the intercept, and all its columns stay. reference_code_design
    below dropped a level of such a group as well (80 of the 196 columns it
    would have dropped on the 38 recorded Phase 1j designs), which would have
    merged those students into the reference category. That function was
    called from one place, on a line that raised before the call, and has run
    in no recorded run; the host no longer calls it.

    The record (design_rank_check.json in the run's folder, and the returned
    mapping) names the complete groups and the incomplete ones, the rank, and
    the columns that add nothing when the design is deficient. It names no
    reference level: the engine and the helper choose their own and record
    them.

    Returns None when the run has no design file to check. A file that cannot
    be read raises, as the caller expects of the data stage's files.
    """
    import hashlib
    import os

    import numpy as np

    path = os.path.join(output_dir, design_file)
    if not os.path.exists(path):
        return None
    columns, rows = _read_design(path)
    groups = _categorical_groups(columns, rows, spec, protected)
    values = {column: _float_column(rows, column) for column in columns}

    complete: dict[str, list[str]] = {}
    incomplete: dict[str, dict[str, Any]] = {}
    other: list[str] = []
    set_aside: set[str] = set()
    for variable in sorted(groups):
        members = [column for column in groups[variable] if column in values]
        if len(members) < 2 or not rows:
            continue
        matrix = np.column_stack([values[column] for column in members])
        if np.isnan(matrix).any() or matrix.min() < -1e-9 or matrix.max() > 1.0 + 1e-9:
            # Several columns under one name that are no indicators (a score
            # and a column derived from it): not a dummy group at all.
            other.append(variable)
            continue
        off = int(np.sum(np.abs(matrix.sum(axis=1) - 1.0) > 1e-9))
        if off == 0:
            complete[variable] = list(members)
            set_aside.add(sorted(members)[-1])
        else:
            incomplete[variable] = {
                "columns": list(members),
                "rows_not_summing_to_one": off,
            }

    kept = [column for column in columns if column not in set_aside]
    constant = [
        column
        for column in kept
        if rows and float(np.nanstd(values[column])) == 0.0
    ]
    dependent: list[str] = []
    rank = 0
    if rows:
        design = np.column_stack(
            [np.ones(len(rows))] + [np.nan_to_num(values[column]) for column in kept]
        )
        rank = int(np.linalg.matrix_rank(design))
        if rank < len(kept) + 1:
            basis = [0]
            current = 1
            for index in range(1, len(kept) + 1):
                candidate_rank = int(np.linalg.matrix_rank(design[:, basis + [index]]))
                if candidate_rank > current:
                    basis.append(index)
                    current = candidate_rank
                else:
                    dependent.append(kept[index - 1])
    with open(path, "rb") as handle:
        design_sha256 = hashlib.sha256(handle.read()).hexdigest()
    record: dict[str, Any] = {
        "schema": "design-rank-check/1",
        "frame": design_file,
        "frame_sha256": design_sha256,
        "n_rows": len(rows),
        "n_columns": len(columns),
        "protected_columns": [column for column in protected if column in values],
        "complete_groups": complete,
        "incomplete_groups": incomplete,
        "multi_column_variables_that_are_no_indicators": other,
        "n_levels_set_aside": len(set_aside),
        "n_columns_checked": len(kept),
        "rank_with_intercept": rank,
        "full_rank_with_intercept": bool(rows) and rank == len(kept) + 1,
        "dependent_columns": dependent,
        "constant_columns": constant,
        "files_rewritten": [],
        "note": (
            "A check and a record. One level of each complete dummy group is "
            "set aside for the rank only; no file was rewritten and no "
            "reference level is chosen here. The estimators choose their own "
            "and record them."
        ),
    }
    with open(
        os.path.join(output_dir, DESIGN_RANK_CHECK_FILE), "w", encoding="utf-8"
    ) as handle:
        json.dump(record, handle, indent=2)
        handle.write(chr(10))
    return record


def reference_code_design(
    output_dir: str,
    *,
    spec: dict | None = None,
    design_files: tuple[str, ...] = ("train_X.csv", "test_X.csv"),
    protected: tuple[str, ...] = (),
) -> Optional[CollinearityReport]:
    """Reference-code the causal design matrices on disk, and report on them.

    NOT CALLED BY THE HOST (the trial of 2026-11-18). Its one caller read a
    name that did not exist, so it ran in no recorded run, and as written it
    drops a level of a group that is not complete; see check_design_rank
    above, which the host calls instead. Kept, with its tests, for a later
    design of its own.

    Runs on the frame the estimator receives (train_X.csv), before the
    canonical analysis frame is built, so every downstream consumer -- the
    Analyst's generated code, the certified helper, the collinearity report --
    sees one full-column-rank matrix.

    * one reference level per categorical dummy group: the most frequent level
      in train, ties broken by name. The dropped column and the level name are
      recorded in reference_levels so Methods can name it;
    * a constant (zero-variance) column is dropped and recorded with the
      statistic that justified it, the Phase 1b rule;
    * the surviving matrix must have full column rank. rank_deficient and
      dependent_columns report the columns that still add nothing, and the
      caller stops the stage with a message naming them (PHASE1I section 1).

    Returns None when the run has no design matrix to check.
    """
    import csv
    import os

    import numpy as np

    present = [
        name for name in design_files if os.path.exists(os.path.join(output_dir, name))
    ]
    if not present:
        return None
    train_path = os.path.join(output_dir, present[0])
    columns, rows = _read_design(train_path)
    report = CollinearityReport(
        schema="design-reference-coding",
        frame=present[0],
        n_rows=len(rows),
        n_columns_in=len(columns),
        columns_in=list(columns),
    )
    groups = _categorical_groups(columns, rows, spec, protected)
    drop_reasons: dict[str, dict[str, Any]] = {}

    for variable in sorted(groups):
        members = [column for column in groups[variable] if column in columns]
        if len(members) < 2:
            continue
        counts = {
            column: int(np.sum(_float_column(rows, column))) for column in members
        }
        reference = max(members, key=lambda column: (counts[column], column))
        level = (
            reference[len(variable) + 1:]
            if reference.startswith(variable + "_")
            else reference
        )
        report.reference_levels[variable] = {
            "reference_level": level,
            "dropped_column": reference,
            "n_rows_at_reference_level": counts[reference],
            "levels": {
                (
                    column[len(variable) + 1:]
                    if column.startswith(variable + "_")
                    else column
                ): counts[column]
                for column in members
            },
        }
        drop_reasons[reference] = {
            "column": reference,
            "reason": "reference level for a categorical variable (full-rank encoding)",
            "statistic": float(counts[reference]),
            "variable": variable,
        }

    # Constant columns cannot be estimated and are not collinear in a useful
    # sense; the Phase 1b rule drops them, recorded.
    for column in columns:
        if column in protected or column in drop_reasons:
            continue
        values = _float_column(rows, column)
        if float(np.nanstd(values)) == 0.0:
            drop_reasons[column] = {
                "column": column,
                "reason": "constant column",
                "statistic": 0.0,
            }

    kept = [column for column in columns if column not in drop_reasons]
    report.dropped = [
        drop_reasons[column] for column in columns if column in drop_reasons
    ]
    report.columns_out = kept
    report.n_columns_out = len(kept)
    rank, dependent = _rank_and_dependent(rows, kept)
    report.rank = rank
    report.dependent_columns = dependent
    if dependent:
        # Name the dependent columns for the stage-stop message, and do not
        # rewrite the matrices: the caller retries the DataEngineer instead.
        report.rank_deficient = True
        report.condition_number = 0.0
    else:
        report.rank_deficient = False
        if len(kept) > 1:
            matrix = np.column_stack([_float_column(rows, column) for column in kept])
            try:
                report.condition_number = float(
                    np.linalg.cond(np.nan_to_num(matrix))
                )
            except Exception:  # noqa: BLE001 - a diagnostic never blocks
                report.condition_number = float("inf")
        selected_set = set(kept)
        for name in present:
            path = os.path.join(output_dir, name)
            fieldnames, data = _read_design(path)
            selected = [column for column in fieldnames if column in selected_set]
            with open(path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=selected, extrasaction="ignore"
                )
                writer.writeheader()
                writer.writerows(data)
    with open(
        os.path.join(output_dir, "collinearity_report.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(report.to_dict(), handle, indent=2)
        handle.write(chr(10))
    return report


def reference_code_frame(
    frame: Any,
    *,
    spec: dict | None = None,
    protected: tuple[str, ...] = (),
    drop_constant: bool = True,
) -> tuple[Any, dict]:
    """Reference-code an in-memory design frame for an estimator.

    The same rule as reference_code_design, exposed for code paths that hold
    the design in memory (the canonical analysis frame, a certified helper's
    covariates). Returns (new_frame, record); the record carries the reference
    level per variable and the columns dropped, so a caller can name them. A
    frame that is still rank-deficient after coding reports rank_deficient and
    dependent_columns instead of silently proceeding.
    """
    import numpy as np
    import pandas as pd

    columns = [str(column) for column in frame.columns]
    rows = frame.to_dict("records")
    groups = _categorical_groups(columns, rows, spec, protected)
    drop_reasons: dict[str, dict[str, Any]] = {}
    reference_levels: dict[str, dict[str, Any]] = {}
    numeric_cache: dict[str, Any] = {}

    def values(column: str) -> Any:
        if column not in numeric_cache:
            numeric_cache[column] = (
                pd.to_numeric(frame[column], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
        return numeric_cache[column]

    for variable in sorted(groups):
        members = [column for column in groups[variable] if column in columns]
        if len(members) < 2:
            continue
        counts = {column: int(np.sum(values(column))) for column in members}
        reference = max(members, key=lambda column: (counts[column], column))
        level = (
            reference[len(variable) + 1:]
            if reference.startswith(variable + "_")
            else reference
        )
        reference_levels[variable] = {
            "reference_level": level,
            "dropped_column": reference,
            "n_rows_at_reference_level": counts[reference],
            "levels": {
                (
                    column[len(variable) + 1:]
                    if column.startswith(variable + "_")
                    else column
                ): counts[column]
                for column in members
            },
        }
        drop_reasons[reference] = {
            "column": reference,
            "reason": "reference level for a categorical variable (full-rank encoding)",
            "statistic": float(counts[reference]),
            "variable": variable,
        }
    if drop_constant:
        for column in columns:
            if column in protected or column in drop_reasons:
                continue
            if float(np.nanstd(values(column))) == 0.0:
                drop_reasons[column] = {
                    "column": column,
                    "reason": "constant column",
                    "statistic": 0.0,
                }
    kept = [column for column in columns if column not in drop_reasons]
    coded = frame[kept].copy()
    # Only numeric columns form the design; a bookkeeping column such as the
    # train/test split is carried through untouched and never enters the rank.
    design_columns = [
        column for column in kept if pd.api.types.is_numeric_dtype(coded[column])
    ]
    matrix = np.nan_to_num(coded[design_columns].to_numpy(dtype=float))
    rank = int(np.linalg.matrix_rank(matrix))
    dependent: list[str] = []
    if rank < len(design_columns):
        basis: list[int] = []
        current_rank = 0
        for index in range(len(design_columns)):
            candidate = basis + [index]
            candidate_rank = int(np.linalg.matrix_rank(matrix[:, candidate]))
            if candidate_rank > current_rank:
                basis = candidate
                current_rank = candidate_rank
            else:
                dependent.append(design_columns[index])
    record = {
        "schema": "design-reference-coding",
        "columns_in": columns,
        "columns_out": kept,
        "design_columns": design_columns,
        "n_columns_in": len(columns),
        "n_columns_out": len(kept),
        "n_design_columns": len(design_columns),
        "rank": rank,
        "rank_deficient": bool(dependent),
        "dependent_columns": dependent,
        "reference_levels": reference_levels,
        "dropped": [
            drop_reasons[column] for column in columns if column in drop_reasons
        ],
        "rule": (
            "reference-code one level per categorical dummy group (the most "
            "frequent level in train, ties by name), drop constant columns, "
            "and require full column rank"
        ),
    }
    return coded, record


def design_header(
    output_dir: str,
    design_files: tuple[str, ...] = ("train_X.csv", "test_X.csv"),
) -> Optional[list[str]]:
    """The header of the design file check_and_repair reads (the first one
    present), or None when the run has none. The caller names the protected
    columns from it (Phase 1j batch 39)."""
    import csv

    for name in design_files:
        path = os.path.join(output_dir, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8", newline="") as handle:
                return list(next(csv.reader(handle), None) or [])
    return None


def check_and_repair(
    output_dir: str,
    *,
    design_files: tuple[str, ...] = ("train_X.csv", "test_X.csv"),
    protected: tuple[str, ...] = (),
    where: str = "",
) -> Optional[CollinearityReport]:
    """Drop non-estimable columns from the engineered matrices, on disk.

    Returns None when the run has no design matrix to check (a study that
    analyses a scale, not a model). ``where`` names the point of the run
    (Phase 1j batch 43: the guard runs again before a revision cycle's
    Analyst); a report already in the folder is kept in ``earlier``, and the
    files as the guard leaves them are hashed in ``design_sha256``.
    """
    import csv

    present = [f for f in design_files if os.path.exists(os.path.join(output_dir, f))]
    if not present:
        return None
    train_path = os.path.join(output_dir, present[0])
    with open(train_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    keep, report = analyse(rows, columns, protected=protected)
    report.frame = present[0]
    report.columns_in = list(columns)
    report.columns_out = list(keep)
    report.where = str(where or "")
    # K3: a reference-coding pass may already have written its record (and the
    # reference levels Methods must name) for this frame. This later check must
    # not erase that evidence: carry the reference levels forward.
    existing_path = os.path.join(output_dir, "collinearity_report.json")
    if os.path.exists(existing_path):
        try:
            with open(existing_path, encoding="utf-8") as handle:
                existing = json.load(handle)
            if isinstance(existing, dict) and isinstance(
                existing.get("reference_levels"), dict
            ):
                report.reference_levels = dict(existing["reference_levels"])
            # Phase 1j batch 43: an earlier run of the guard stays on record.
            if isinstance(existing, dict) and existing.get("schema") == report.schema:
                earlier = [item for item in (existing.get("earlier") or []) if isinstance(item, dict)]
                earlier.append({
                    "where": str(existing.get("where") or ""),
                    "frame": existing.get("frame"),
                    "n_columns_in": existing.get("n_columns_in"),
                    "n_columns_out": existing.get("n_columns_out"),
                    "rank": existing.get("rank"),
                    "dropped": [
                        str(item.get("column"))
                        for item in (existing.get("dropped") or [])
                        if isinstance(item, dict)
                    ],
                })
                report.earlier = earlier
        except (OSError, ValueError):
            pass
    if len(keep) != len(columns):
        for name in present:
            path = os.path.join(output_dir, name)
            with open(path, encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                fieldnames = list(reader.fieldnames or [])
                data = list(reader)
            kept = [c for c in fieldnames if c in keep]
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=kept, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(data)
    report.design_sha256 = {name: _file_sha256(os.path.join(output_dir, name)) for name in present}
    with open(
        os.path.join(output_dir, "collinearity_report.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(report.to_dict(), fh, indent=2)
    return report


def _file_sha256(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def design_unchanged(output_dir: str) -> bool:
    """Are the design files exactly as the guard's last record left them
    (Phase 1j batch 43, its second look)? A revision cycle that reruns only
    the Analyst reaches the guard again with files it has already guarded;
    run again, it would drop nothing and its record would say so, while the
    columns it dropped before are still gone (8 of the 35 recorded runs
    whose first pass dropped columns end on such a cycle). A record without
    hashes (older runs, another writer) is never "unchanged"."""
    try:
        with open(os.path.join(output_dir, "collinearity_report.json"), encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return False
    hashes = record.get("design_sha256") if isinstance(record, dict) else None
    if not isinstance(hashes, dict) or not hashes:
        return False
    for name, digest in hashes.items():
        path = os.path.join(output_dir, str(name))
        if not os.path.exists(path) or _file_sha256(path) != digest:
            return False
    return True
