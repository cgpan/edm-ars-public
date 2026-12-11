"""Who has a treatment value: the host's own count for a causal run.

Phase 1j batch 30. In the 38 recorded causal runs of Phase 1j the data stage
decided by itself which students have a treatment value, and no two runs of
the self-efficacy cells needed to agree: 18 runs analysed students who have
none (an empty cell compared with the median gives False, and the cast makes
it 0; or the cell was filled in by an imputer), 9 left out 117 students whose
value is the real scale value -1.00, and one released run split strictly
above the median, as its own refined spec had worded it (4,723 treated),
where the pipeline's recipe and 17 of the 21 recorded specs split at or above
it (8,247; 3,524 students sit on the median, and the locked specs say only
"above versus below"). No self-efficacy run on record analysed the 14,042
students who have an outcome and a value, in the arms 8,247 and 5,795.

So the host counts. From the extraction (analytic_input.csv as
src.data_extraction writes it, in which a reserved code of a continuous
variable is already empty: -8 and -9, and every whole negative number
below the variable's registry range) and the run's spec:

* the students with an observed outcome;
* of those, the students with a treatment value, and the others by reason
  (which reserved code the cell held, in the codebook's general words for
  the code where src.data_extraction.RESERVED_CODE_WORDS gives them; or an
  empty cell);
* for a median split: the median of the students with an outcome and a
  value, unweighted, taken before any split into train and test; the arms
  "at or above" and "below"; how many sit on the median;
* for a treatment that is 0/1 already: the arms as counted.

The record goes into data_manifest.json under "treatment_facts". The Data
Engineer's own validation compares the files it wrote with it (check_files),
on every execution of the data stage, and fails closed where the host could
not count.

"A value" is the same for a treatment of any type: a cell that is not empty
after the extraction's masking. For a derived treatment (one built by a
recipe from a source column) the derived column is empty where its source
has no value, and the reasons are read from the source column's codes.

The host counts only where it can tell a value from a reserved code by
the registry; otherwise it does not count, and the run stops before its
data stage's model call. It counts where:

* the treatment is a declared median split of numbers or a column of 0
  and 1 (a labelled treatment is neither: the yes/no variables of the
  public-use files are text, so a raw labelled treatment stops unless a
  recipe has derived a 0/1 column from it); and
* every numeric column the treatment is read from (the treatment itself,
  or the source of a derived one) is either a continuous variable with a
  registry range that holds no number outside that range after the
  extraction, or a column of 0 and 1 only. A labelled source column counts
  by its labels: the extraction has emptied its missing-value labels by
  its list.

So a code above a range, or any number other than 0 and 1 in a numeric
column with no range, stops the run instead of being counted as a value
(a dataset whose registry gives no ranges, as one drafted by
src.onboarding does today, stops on every numeric treatment that is not
0 and 1 only). The host trusts the registry's ranges:
a reserved code inside a range would be counted as a value. The ranges of
HSLS:09 and ELS:2002 were surveyed on their public-use files by the
builder; ELS:2002's BYMATHSE is rounded at both ends, so a median split of
it stops here.

The tie rule of a median split is the host's and is one rule for every
run: at or above the median is 1, as the data stage's recipe has always
had it; whatever words a run's spec uses for the split, this is the
definition the files are held to. The panel design (causal_did) is not
covered here: it has a contract of its own and no treatment column of this
kind.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

SCHEMA = "treatment-facts/1"
CAUSAL_KINDS: tuple[str, ...] = ("causal_soo", "causal_itr")
MEDIAN_SPLIT = "median_split_binary"
#: The key under which a data report accounts for rows it left out because a
#: covariate had no value (a complete-case sample). The only shortfall the
#: check accepts, and only with its count.
ACCOUNTED_KEY = "rows_dropped_missing_covariates"


def _role(spec: Mapping[str, Any], role: str) -> Optional[str]:
    from src.derived_recipes import spec_role_variables

    for name, found in spec_role_variables(spec).items():
        if found == role:
            return str(name)
    return None


def _code_text(code: float) -> str:
    return str(int(code)) if float(code).is_integer() else str(code)


def compute(
    frame: Any,
    spec: Mapping[str, Any],
    *,
    raw_codes: Optional[Mapping[str, Any]] = None,
    entries: Optional[Mapping[str, Mapping[str, Any]]] = None,
    derived: Optional[Mapping[str, Mapping[str, Any]]] = None,
    general_labels: Optional[Mapping[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """The treatment facts of a causal run, or None for any other task type.

    ``frame`` is the extraction after masking. ``raw_codes`` maps a column to
    a Series that holds, for each cell the extraction emptied, the reserved
    code the cell held (and no value elsewhere). ``entries`` are the
    registry's variable entries; ``derived`` the manifest's record of the
    derived columns built for this run. ``general_labels`` are the
    codebook's general words for the dataset's reserved codes, by code
    (src.data_extraction.reserved_code_words), used where the variable's own
    entry gives none.
    """
    import pandas as pd

    if str(spec.get("task_type") or "") not in CAUSAL_KINDS:
        return None
    treatment = _role(spec, "treatment")
    outcome = _role(spec, "outcome")
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "task_type": str(spec.get("task_type")),
        "treatment_variable": treatment,
        "outcome_variable": outcome,
        "countable": False,
    }
    if not treatment or not outcome:
        record["why_not"] = "the spec names no treatment or no outcome variable"
        return record
    missing = [name for name in (treatment, outcome) if name not in frame.columns]
    if missing:
        record["why_not"] = "not a column of the extraction: " + ", ".join(missing)
        return record

    declaration = (derived or {}).get(treatment) or {}
    sources = [str(name) for name in (declaration.get("source_columns") or [])]
    source = sources[0] if len(sources) == 1 else treatment
    record["source_column"] = source
    record["derived"] = bool(declaration)

    # Can the host tell a value from a reserved code in each column the
    # treatment is read from (the treatment itself, or the source of a
    # derived one)? By the registry it can where the column is a continuous
    # variable with a range and every number left after the extraction lies
    # inside it, or where the column holds only 0 and 1. A labelled column
    # counts by its labels (the extraction emptied its missing-value labels
    # by its list). Anywhere else a number may be a code the extraction does
    # not know (a code above a range, or any code in a column with no
    # range), and it would be counted as a value.
    from src.data_extraction import registry_range

    unreadable = []
    for name in dict.fromkeys(sources + [treatment]):
        if name not in frame.columns:
            continue
        present = frame[name].notna()
        numbers = pd.to_numeric(frame[name], errors="coerce")
        if bool((present & numbers.isna()).any()):
            continue  # a labelled column
        values = numbers[present]
        bounds = registry_range((entries or {}).get(name))
        if bounds is not None:
            outside = int(((values < bounds[0]) | (values > bounds[1])).sum())
            if outside:
                unreadable.append(
                    f"{name} holds {outside:,} numbers outside its registry range "
                    f"[{bounds[0]:g}, {bounds[1]:g}] after the extraction"
                )
        elif not set(float(value) for value in values.unique()) <= {0.0, 1.0}:
            unreadable.append(f"{name} has no registry range and holds numbers other than 0 and 1")
    if unreadable:
        record["why_not"] = (
            "the host cannot tell a value from a reserved code here: " + "; ".join(unreadable)
        )
        return record

    with_outcome = frame[outcome].notna()
    has_value = frame[treatment].notna()
    analysed = with_outcome & has_value
    left_out = with_outcome & ~has_value
    record.update(
        {
            "n_rows": int(len(frame)),
            "n_with_outcome": int(with_outcome.sum()),
            "n_with_outcome_and_treatment_value": int(analysed.sum()),
            "n_with_outcome_no_treatment_value": int(left_out.sum()),
        }
    )

    # Why a student with an outcome has no treatment value.
    labels: Mapping[str, Any] = {}
    codebook = ((entries or {}).get(source) or {}).get("codebook")
    if isinstance(codebook, Mapping) and isinstance(codebook.get("missing_code_labels"), Mapping):
        labels = codebook["missing_code_labels"]
    reasons: list[dict[str, Any]] = []
    explained = 0
    codes = (raw_codes or {}).get(source)
    if codes is not None:
        held = codes[left_out].dropna()
        for code in sorted(set(float(value) for value in held.unique())):
            n = int((held == code).sum())
            text = _code_text(code)
            label = labels.get(text, labels.get(int(code) if float(code).is_integer() else code))
            if not label and isinstance(general_labels, Mapping):
                label = general_labels.get(text)
            reasons.append({"code": text, "n": n, "label": str(label) if label else None})
            explained += n
    rest = int(left_out.sum()) - explained
    if rest:
        reasons.append({"code": None, "n": rest, "label": "no value in the data file"})
    record["no_treatment_value_by_reason"] = reasons

    # The arms.
    operationalization = ""
    if isinstance(spec.get("treatment"), Mapping):
        operationalization = str(spec["treatment"].get("operationalization") or "")
    values = pd.to_numeric(frame.loc[analysed, treatment], errors="coerce")
    arms: dict[str, Any] = {"known": False}
    if values.isna().any():
        arms["why_not"] = "the treatment column holds cells that are no numbers"
    elif operationalization == MEDIAN_SPLIT:
        median = float(values.median()) if len(values) else float("nan")
        arms = {
            "known": True,
            "rule": "median_split_binary: 1 where the value is at or above the median, 0 below",
            "median": median,
            "median_taken_on": (
                "the students with an outcome and a treatment value, unweighted, "
                "before any split into train and test"
            ),
            "n_treated": int((values >= median).sum()),
            "n_control": int((values < median).sum()),
            "n_on_the_median": int((values == median).sum()),
        }
    elif set(float(value) for value in values.unique()) <= {0.0, 1.0}:
        arms = {
            "known": True,
            "rule": "the treatment column is 0/1 as the extraction built it",
            "n_treated": int((values == 1.0).sum()),
            "n_control": int((values == 0.0).sum()),
        }
    else:
        arms["why_not"] = (
            "the treatment is neither a declared median split nor a 0/1 column; "
            "the host does not know how it is split"
        )
    record["arms"] = arms
    if not arms.get("known"):
        # The host cannot say which cells of such a column are values (a
        # reserved code it does not know would count as one), so it does not
        # hold any file to this count.
        record["why_not"] = (
            "the treatment column "
            + treatment
            + " is neither a declared median split of numbers nor a column of 0 and 1 ("
            + str(arms.get("why_not"))
            + "); the host cannot say which of its cells are values"
        )
        return record
    record["countable"] = True
    return record


def treatment_column(columns: Any, spec: Mapping[str, Any]) -> Optional[str]:
    """The treatment column of the design files, by the contract's spellings."""
    variable = ""
    if isinstance(spec.get("treatment"), Mapping):
        variable = str(spec["treatment"].get("variable") or "")
    present = [str(name) for name in columns]
    for candidate in (variable + "_binary", variable + "_derived", variable):
        if variable and candidate in present:
            return candidate
    return None


def check_files(
    facts: Optional[Mapping[str, Any]],
    train_X: Any,
    test_X: Any,
    data_report: dict[str, Any],
    spec: Mapping[str, Any],
    record: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Compare the two design files with the host's count. Returns the faults.

    Every sentence is composed from the files' rows. ``data_report`` gets the
    analysed n from the files (analytic_n, with a warning when the model's
    own figure differed) and nothing else: every number of the data report
    becomes a key the Writer may print (src.numbers.inventory), typed by
    words in its name, so the record of the comparison does not go there.
    It is written into ``record`` when the caller gives one; the Data
    Engineer writes that to treatment_check.json in the run's folder.
    """
    import pandas as pd

    if str(spec.get("task_type") or "") not in CAUSAL_KINDS:
        return []
    if record is not None:
        record.clear()
        record.update({"schema": "treatment-check/1", "passed": False, "countable": False})
    if not isinstance(facts, Mapping) or not facts.get("countable"):
        why = (facts or {}).get("why_not") if isinstance(facts, Mapping) else None
        return [
            "The host could not count the students who have a treatment value ("
            + (str(why) if why else "data_manifest.json holds no treatment_facts for this causal run")
            + "), so the files of the data stage cannot be checked against it. "
            "This run stops here: it is not a fault the data code can repair."
        ]
    expected = int(facts["n_with_outcome_and_treatment_value"])
    with_outcome = int(facts["n_with_outcome"])
    rows = int(len(train_X)) + int(len(test_X))
    check: dict[str, Any] = {
        "schema": "treatment-check/1",
        "countable": True,
        "rows_in_files": rows,
        "host_n_with_outcome_and_treatment_value": expected,
    }
    faults: list[str] = []
    rule = (
        " The rule: after the rows with no outcome, drop every row whose "
        + str(facts.get("source_column") or facts.get("treatment_variable"))
        + " has no value, before the treatment is split or anything is imputed; "
        "the treatment column is never imputed, scaled or encoded."
    )
    arms = facts.get("arms") or {}

    accounted_raw = data_report.get(ACCOUNTED_KEY)
    try:
        accounted = int(accounted_raw) if accounted_raw not in (None, "") else 0
    except (TypeError, ValueError):
        accounted = 0
    check["accounted_under_" + ACCOUNTED_KEY] = accounted

    if rows == expected and accounted:
        faults.append(
            "train_X.csv and test_X.csv hold "
            + f"{rows:,} rows together, which is every one of the {expected:,} students who "
            + "have an outcome and a treatment value, but the data report says "
            + f"{accounted:,} rows were dropped for a covariate with no value "
            + f"({ACCOUNTED_KEY}). Both cannot be true: report 0 there, or the rows that "
            + "were really dropped."
        )
    if rows > expected:
        faults.append(
            "train_X.csv and test_X.csv hold "
            + f"{rows:,} rows together; {expected:,} of the {with_outcome:,} students with an "
            + "outcome have a treatment value. "
            + f"{rows - expected:,} rows therefore carry a treatment that was filled in, or "
            + "read from an empty cell or a reserved code."
            + rule
        )
    elif rows < expected and accounted != expected - rows:
        faults.append(
            "train_X.csv and test_X.csv hold "
            + f"{rows:,} rows together, {expected - rows:,} fewer than the {expected:,} students "
            + "who have an outcome and a treatment value, and the data report accounts for "
            + f"{accounted:,} of them under {ACCOUNTED_KEY}. A student with a treatment value "
            + "is left out only for a covariate with no value, and then with that count in the "
            + "data report; a value such as -1 is a value unless the extraction has emptied it."
            + rule
        )

    column = treatment_column(train_X.columns, spec)
    if column is None or column not in test_X.columns:
        faults.append(
            "The treatment column is not in both design files under one of its names ("
            + ", ".join(
                str(facts.get("treatment_variable")) + suffix for suffix in ("_binary", "_derived", "")
            )
            + ")."
        )
    else:
        both = pd.concat([train_X[column], test_X[column]], ignore_index=True)
        numeric = pd.to_numeric(both, errors="coerce")
        not_binary = int((~numeric.isin([0, 1])).sum())
        n_treated = int((numeric == 1).sum())
        n_control = int((numeric == 0).sum())
        check.update({"treatment_column": column, "n_treated_in_files": n_treated, "n_control_in_files": n_control})
        if not_binary:
            faults.append(
                "The treatment column " + column + " holds " + f"{not_binary:,} cells that are "
                "neither 0 nor 1 (an empty cell counts)." + rule
            )
        elif arms.get("known"):
            host_treated, host_control = int(arms["n_treated"]), int(arms["n_control"])
            check.update({"host_n_treated": host_treated, "host_n_control": host_control})
            exact = rows == expected
            wrong = (
                (n_treated, n_control) != (host_treated, host_control)
                if exact
                else (n_treated > host_treated or n_control > host_control)
            )
            if wrong and not faults:
                faults.append(
                    "The treatment column " + column + " holds " + f"{n_treated:,} students at 1 "
                    + f"and {n_control:,} at 0; the host counts {host_treated:,} and "
                    + f"{host_control:,} ("
                    + str(arms.get("rule"))
                    + (
                        "; median " + format(float(arms["median"]), ".4g")
                        if "median" in arms
                        else ""
                    )
                    + (
                        ""
                        if exact
                        else "; with rows left out for a covariate neither arm can be larger"
                    )
                    + ")."
                    + rule
                )

    reported = data_report.get("analytic_n")
    if reported != rows:
        data_report.setdefault("warnings", []).append(
            "analytic_n set from the files by the host: "
            + f"{rows:,} rows in train_X.csv and test_X.csv (the data report said "
            + str(reported)
            + ")."
        )
    data_report["analytic_n"] = rows
    check["passed"] = not faults
    check["faults"] = list(faults)
    if record is not None:
        record.clear()
        record.update(check)
    return faults


def instruction_lines(facts: Optional[Mapping[str, Any]]) -> list[str]:
    """What the Data Engineer is told about the treatment, from the host's count.

    One place: the rule (a row with no treatment value is dropped on the
    source column, after the rows with no outcome, before the treatment is
    coded, before the split and before any imputation), the host's numbers,
    and that the host compares the files with them. Empty for a run that is
    not causal or that the host could not count.
    """
    if not isinstance(facts, Mapping) or not facts.get("countable"):
        return []
    treatment = str(facts.get("treatment_variable"))
    source = str(facts.get("source_column") or treatment)
    outcome = str(facts.get("outcome_variable"))
    expected = int(facts["n_with_outcome_and_treatment_value"])
    none = int(facts["n_with_outcome_no_treatment_value"])
    lines = [
        "## The treatment: who is analysed (counted by the host from analytic_input.csv)",
        f"- {int(facts['n_with_outcome']):,} students have an outcome ({outcome}). "
        f"{expected:,} of them have a value of {treatment}; {none:,} have none.",
    ]
    reasons = []
    for entry in facts.get("no_treatment_value_by_reason") or []:
        code = entry.get("code")
        label = entry.get("label")
        words = str(label) if label else "no value"
        reasons.append(
            f"{int(entry.get('n') or 0):,} {words}" + (f" (code {code})" if code is not None else "")
        )
    if reasons:
        lines.append(
            "- Why the others have none: " + "; ".join(reasons) + ". Their cells of "
            + (source if source == treatment else treatment + " (built from " + source + ")")
            + " are empty in the file."
        )
    lines.append(
        "- THE RULE: right after you drop the rows with no outcome, drop every row whose "
        + treatment
        + " is empty. Do it BEFORE the treatment is coded, before the train/test split and "
        "before any imputation. A student with no treatment value is not analysed: never "
        "impute, scale or encode the treatment column, and never let an empty cell be "
        "compared with a cut (an empty cell compared with a median is False and becomes 0)."
    )
    arms = facts.get("arms") or {}
    if arms.get("known") and "median" in arms:
        lines.append(
            "- The split is a DEFINITION, not a fitted parameter (it is exempt from "
            "\"never fit on the full dataset\"), and it is the same in every run whatever "
            "words the specification above uses for it: take the median of "
            + treatment
            + f" on those {expected:,} students, unweighted, before the train/test split. "
            f"It is {format(float(arms['median']), '.4g')}. Code 1 where the value is AT OR ABOVE "
            f"the median ({int(arms['n_treated']):,} students) and 0 below it "
            f"({int(arms['n_control']):,})."
        )
    elif arms.get("known"):
        lines.append(
            f"- Of those {expected:,} students {int(arms['n_treated']):,} have the treatment (1) "
            f"and {int(arms['n_control']):,} do not (0)."
        )
    lines.append(
        "- The host compares your files with this count, every time your code runs: "
        f"train_X.csv and test_X.csv together must hold {expected:,} rows"
        + (
            f", {int(arms['n_treated']):,} at 1 and {int(arms['n_control']):,} at 0"
            if arms.get("known")
            else ""
        )
        + ". Fewer rows pass only when you dropped rows for a covariate with no value and "
        f"data_report.json gives their exact count under {ACCOUNTED_KEY}; a real value "
        "such as -1.00 is a value and its student stays."
    )
    lines.append("")
    return lines
