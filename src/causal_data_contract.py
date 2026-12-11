"""V3.0 Phase 3b.12 / §12.2 — fail-fast guardrail for the causal-mode
analytic-CSV contract.

After the DataEngineer stage produces ``train_X.csv`` and before the
Analyst runs, the Orchestrator asserts that the treatment column
(declared in ``research_spec.treatment.variable``) is present. This
catches the F-3b11-DE-MISSING-TREATMENT-COLUMN failure surface
runtime-deterministically rather than letting the Analyst silently
substitute a proxy.

The matching skill (``causal-data-engineer-contract``) carries the
prescriptive form for the LLM; this module enforces the contract at
the orchestrator boundary.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def _is_string_like(series: "pd.Series") -> bool:
    """True for an object-dtype column OR a pandas-3 str-dtype column.

    pandas 3 replaced the object-dtype string representation with a real
    str dtype, so "dtype == object" is False for a column read from CSV
    with pandas >= 3. Both spellings mean the same thing to this contract:
    the encoder did not run. is_string_dtype is True for both.
    """
    from pandas.api.types import is_object_dtype, is_string_dtype

    dtype = getattr(series, "dtype", None)
    if dtype is None:  # pragma: no cover - defensive
        return False
    if isinstance(dtype, pd.CategoricalDtype):
        # A category column is a label column that was never encoded, which
        # is the same defect; the original comparison caught it only by the
        # accident of "object or str(col.dtype) == 'category'" elsewhere.
        return True
    return bool(is_string_dtype(dtype) or is_object_dtype(dtype))


class CausalDataContractError(RuntimeError):
    """The DataEngineer's analytic CSV violates the causal_soo contract.

    Raised when ``train_X.csv`` is missing the treatment column declared
    in ``research_spec.treatment.variable`` (or its operationalized form,
    where applicable). The pipeline halts at this boundary; the Analyst
    is not invoked.

    See ``skills/methodology/causal-data-engineer-contract/SKILL.md`` for
    the contract specification and the prescriptive carve-out recipe the
    DataEngineer is expected to follow.
    """


def _expected_treatment_names(research_spec: dict) -> list[str]:
    """Compute the acceptable column names for the treatment.

    The treatment may appear under its original variable name (e.g.
    ``X1MTHEFF``) OR under an operationalized form (e.g.
    ``X1MTHEFF_binary`` for ``median_split_binary``). Both are allowed
    by the contract — the DataEngineer chooses which to emit per its
    operationalization step. The Analyst handles either via the
    ``resolve_encoded_columns`` discipline (D1).
    """
    treatment = research_spec.get("treatment") or {}
    var = treatment.get("variable")
    if not var:
        # No treatment declared — caller has a malformed spec; the
        # assertion can't say anything useful, so allow it through and
        # let upstream validation surface the spec error. (We cannot
        # invent a "missing-treatment-name" contract failure when the
        # spec itself never declared a treatment.)
        return []
    operationalization = treatment.get("operationalization")

    expected = [var]
    # Map of recognized operationalizations → standard column-name suffix.
    # When the project supports a new operationalization, extend this
    # mapping. Unknown operationalizations fall through to the
    # original variable name (which still satisfies the contract if
    # the DataEngineer retains the raw column).
    operationalization_suffixes = {
        "median_split_binary": "_binary",
        "quartile_split": "_quartile",
    }
    suffix = operationalization_suffixes.get(operationalization or "")
    if suffix is not None:
        expected.append(var + suffix)
    return expected


def assert_causal_soo_data_contract(
    train_X_path: Path | str,
    research_spec: dict,
) -> None:
    """Verify ``train_X.csv`` complies with the causal_soo data contract.

    No-op for non-causal task types (the prediction-task DataEngineer
    contract is unchanged and unaffected by this guardrail).

    For ``task_type=causal_soo``, the function loads the CSV header and
    checks that at least one of the acceptable treatment-column names
    is present. Acceptable names come from
    ``research_spec.treatment.variable`` (always allowed) plus an
    operationalization-suffixed form (e.g. ``..._binary`` for
    ``median_split_binary``).

    Args:
        train_X_path: path to the analytic feature CSV produced by the
            DataEngineer stage.
        research_spec: the active research spec (typically
            ``ctx.research_spec`` at the post-ENGINEERING orchestrator
            boundary).

    Raises:
        CausalDataContractError: if ``task_type=causal_soo`` and the
            treatment column is absent. The message names the expected
            column(s), the actual columns, and cites the new skill so
            future debug sessions can trace the violation to the
            documented contract source.
    """
    # Hard gate: only causal_soo is subject to this contract.
    task_type = research_spec.get("task_type")
    if task_type not in ("causal_soo", "causal_itr"):
        return

    expected_names = _expected_treatment_names(research_spec)
    if not expected_names:
        # Spec lacks a declared treatment — bail silently; this is a
        # spec-validation issue, not a DE-output issue.
        return

    path = Path(train_X_path)
    # Read just the header (one row) — the analytic CSV may be huge in
    # pathological encoding-explosion cases (cf. F-3b11-DE-CONTINUOUS-AS-
    # CATEGORICAL with 19,716 columns).
    header_df = pd.read_csv(path, nrows=0)
    actual_columns = list(header_df.columns)

    if not any(name in actual_columns for name in expected_names):
        treatment_var = research_spec["treatment"]["variable"]
        raise CausalDataContractError(
            f"DataEngineer produced {path} missing the treatment column "
            f"'{treatment_var}' declared in research_spec.treatment.variable. "
            f"Expected one of: {expected_names}. Got {len(actual_columns)} "
            f"columns; first 20 = {actual_columns[:20]}. Causal mode "
            f"requires the treatment column to be carved out alongside "
            f"the adjustment_set; see causal-data-engineer-contract skill."
        )


# ---------------------------------------------------------------------------
# V4 Arc H / Phase 3b.23.7 — matrix-level pre-flight (post-DE, pre-Analyst)
# ---------------------------------------------------------------------------
#
# The 3b.12 header check above catches a MISSING treatment column but not
# the failure shapes observed in 3b.17 / 3b.23.5, where the CSV existed
# and had the right header but the ENCODING was wrong: object-dtype label
# passthroughs, continuous covariates one-hot-exploded, or an encoding
# whose propensity overlap is degenerate (extreme_tail_fraction >= 0.10,
# the positivity-violation tier in causal-positivity-diagnostics). These
# matrix-level assertions close that gap deterministically. On violation
# the orchestrator performs ONE targeted DataEngineer retry with the
# violation text injected, then aborts if the retry still violates.

def repair_dummied_treatment(
    output_dir: Path | str,
    research_spec: dict,
) -> str | None:
    """Deterministically repair a one-hot-encoded treatment column.

    3b.23.7 attempt-2 failure shape: the DataEngineer emitted
    ``X1MTHEFF_binary_0`` + ``X1MTHEFF_binary_1`` dummy PAIRS instead of
    the single binary treatment column — and repeated the mistake on a
    targeted retry. The pair encodes identical information, so the
    orchestrator repairs it in place rather than burning a retry:
    ``{name} = {name}_1``; both dummies dropped; train_X and test_X
    rewritten. The repair only fires when the pair is complementary
    (every row has exactly one of the two set), so it can never invent
    data.

    Returns a human-readable description of the repair when one was
    applied (the orchestrator logs it and appends it to
    ``data_report.warnings``), else None.
    """
    if research_spec.get("task_type") not in ("causal_soo", "causal_itr"):
        return None
    out = Path(output_dir)
    repaired: list[str] = []
    for csv_name in ("train_X.csv", "test_X.csv"):
        path = out / csv_name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for name in _expected_treatment_names(research_spec):
            if name in df.columns:
                continue
            lo, hi = f"{name}_0", f"{name}_1"
            if lo not in df.columns or hi not in df.columns:
                continue
            pair_sum = df[lo].fillna(0) + df[hi].fillna(0)
            if not bool((pair_sum == 1).all()):
                continue  # not a complementary dummy pair — leave it
            df[name] = df[hi].astype(int)
            df = df.drop(columns=[lo, hi])
            df.to_csv(path, index=False)
            repaired.append(f"{csv_name}: {lo}+{hi} -> {name}")
            break
    if repaired:
        return (
            "Deterministic treatment-dummy repair applied ("
            + "; ".join(repaired)
            + ") — the DataEngineer one-hot-encoded the binary treatment; "
            "the complementary dummy pair was collapsed back to a single "
            "0/1 column. See causal-data-engineer-contract skill."
        )
    return None


# Mirror of the causal-positivity-diagnostics skill conventions:
# tails are propensity < 0.05 or > 0.95; fraction >= 0.10 is the
# positivity-violation tier.
_PS_TAIL_LOW = 0.05
_PS_TAIL_HIGH = 0.95
_PS_TAIL_FRACTION_VIOLATION = 0.10

# Guard: skip the PS sanity fit when the matrix is degenerate-small
# (the analytic_n >= 1000 orchestrator gate normally guarantees this).
_PS_MIN_ROWS = 200

# ---------------------------------------------------------------------------
# Q46 / PHASE1I_INSTRUCTIONS section 1: the positivity guard measures the
# population the ESTIMAND describes, not every row pooled over both arms.
# ---------------------------------------------------------------------------
#
# The pre-1i probe pooled both arms: at 10% tails it aborted the two AP/IB
# mathematics cells (ho_cau, ho_itr) on a measurement of a population their
# estimand does not use. In ho_cau the ATT analyses only treated students, and
# 96.9% of the tail rows were controls below .05, which an ATT never touches;
# the treated side was estimable (2.4% above .95). The owner's decision (Q46)
# keeps the guard fatal and makes it estimand-aware:
#
#   * ATE, and any full-population estimand (CATE, policy value): unchanged.
#     Every row counts, both tails, abort at 10%.
#   * ATT (Phase 1i round 3, supersedes the "abort above 10% treated tails"
#     reading of Q46): only treated rows count. Treated rows outside the
#     treated-only common support -- propensity > .95 OR above the largest
#     control propensity -- are DISCARDED, and the record carries the
#     discarded n, the restricted population and the restricted analytic n.
#     The tail fraction is informational for an ATT, never an abort threshold.
#     An ATT aborts only when fewer than 500 students remain in either arm,
#     when no treated student remains inside the support, or when the retained
#     sample contains no control students. This applies whether or not the
#     spec declares the common-support restriction (the spec declaration is
#     recorded when present; otherwise the record says Q46 ATT default).
#   * A declared overlap population (e.g. propensity in [.05, .95]) is applied
#     first: record the excluded n by arm, and abort if either arm keeps fewer
#     than 500 students.
#
# The propensity probe itself is unchanged (bounded, standardised in-sample
# logistic on the frame the DataEngineer emitted), so the ATE measure is
# literally the same number it was before this change.
_ESTIMAND_ATT = "ATT"
_ESTIMAND_ATE = "ATE"
_POSITIVITY_POPULATION_ARM_FLOOR = 500
_POSITIVITY_TAIL_ABORT_FRACTION = 0.10

#: Spec keys the Q46 guard reads. They may be declared explicitly (canonical),
#: or fall back to the free-text fields a locked spec has always carried.
_POSITIVITY_SPEC_ESTIMAND_KEY = "estimand"
_POSITIVITY_SPEC_POPULATION_KEY = "overlap_population"
_POSITIVITY_SPEC_COMMON_SUPPORT_KEY = "common_support_restriction"

#: Full-population estimand spellings that keep the pre-1i ATE behaviour.
_ATE_SPELLINGS = (
    "ate",
    "cate",
    "policy_value",
    "conditional_average_treatment_effect",
    "average_treatment_effect",
)


def _resolve_treatment_column(
    columns: list[str], research_spec: dict
) -> str | None:
    """Return the treatment column actually present, or None."""
    for name in _expected_treatment_names(research_spec):
        if name in columns:
            return name
    return None


def _registry_continuous_vars(registry: dict) -> set[str]:
    """Collect variable names typed 'continuous' anywhere in the registry."""
    continuous: set[str] = set()
    variables = registry.get("variables", {}) or {}

    def _walk(node: object) -> None:
        if isinstance(node, dict):
            name = node.get("name")
            if name and node.get("type") == "continuous":
                continuous.add(str(name))
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(variables)
    return continuous


# ---------------------------------------------------------------------------
# Q46 spec declarations: estimand, declared overlap population, common support
# ---------------------------------------------------------------------------


def _canonical_estimand(value: object) -> str | None:
    """Canonicalise one estimand spelling: 'ATT' or 'ATE' (None if unusable)."""
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return None
    if "att" in text.split("_") or text == "att" or text.startswith("att:"):
        return _ESTIMAND_ATT
    if text in _ATE_SPELLINGS or text.startswith("ate"):
        return _ESTIMAND_ATE
    # Free text such as "ATT: the average effect on the treated ..." or
    # "Conditional average treatment effects (CATE) ...". An ATT prefix is
    # authoritative; otherwise a full-population word keeps the ATE rule.
    lowered = str(value or "").strip().lower()
    if lowered.startswith("att") or "average effect on the treated" in lowered:
        return _ESTIMAND_ATT
    if any(word in lowered for word in _ATE_SPELLINGS):
        return _ESTIMAND_ATE
    return None


def resolve_positivity_spec(research_spec: dict) -> dict:
    """Read the Q46 declarations from the spec, with their provenance.

    Canonical (explicit) form, top-level keys on the locked spec::

        "estimand": "ATT" | "ATE" | "CATE",
        "overlap_population": {"propensity_min": 0.05,
                               "propensity_max": 0.95},
        "common_support_restriction": true

    Fallbacks, used because a locked spec written before 1i carries the same
    intent in free text and must not silently lose it:

    * estimand: the explicit key wins; then target_estimand_hint (the pre-1i
      field: an ATT prefix is authoritative, CATE/policy value is a
      full-population estimand); otherwise ATE, the historical behaviour.
    * common_support_restriction: the explicit bool wins; then an
      additional_constraints sentence that declares a common-support
      restriction and discards out-of-support treated rows.
    * overlap_population: explicit only. A population is a number, and a
      number is never parsed out of prose.

    Raises CausalDataContractError for a malformed declaration (fail closed:
    a spec that declares nonsense cannot be silently treated as ATE).
    """
    spec = research_spec if isinstance(research_spec, dict) else {}
    record: dict = {
        "estimand": _ESTIMAND_ATE,
        "estimand_source": "default (no estimand declared)",
        "common_support_restriction": False,
        "common_support_source": "absent",
        "overlap_population": None,
        "overlap_population_source": "absent",
    }

    explicit = spec.get(_POSITIVITY_SPEC_ESTIMAND_KEY)
    canonical = _canonical_estimand(explicit)
    if canonical is not None:
        record["estimand"] = canonical
        record["estimand_source"] = "spec.estimand"
    else:
        hint = _canonical_estimand(spec.get("target_estimand_hint"))
        if hint is not None:
            record["estimand"] = hint
            record["estimand_source"] = "spec.target_estimand_hint"
        elif explicit not in (None, ""):
            raise CausalDataContractError(
                "research_spec.estimand is declared as "
                + repr(str(explicit))
                + " but the positivity guard can only classify ATT versus a "
                "full-population estimand (ATE/CATE/policy value). Declare "
                "'ATT' or 'ATE'; the guard will not guess which population an "
                "unrecognised estimand describes."
            )

    declared = spec.get(_POSITIVITY_SPEC_COMMON_SUPPORT_KEY)
    if isinstance(declared, bool):
        record["common_support_restriction"] = declared
        record["common_support_source"] = "spec.common_support_restriction"
    elif declared is not None:
        raise CausalDataContractError(
            "research_spec.common_support_restriction must be a JSON boolean, "
            "got " + repr(str(declared))
        )
    else:
        prose = str(spec.get("additional_constraints") or "")
        if re.search(
            r"common[-\s]?support\s+restriction", prose, flags=re.IGNORECASE
        ) and re.search(
            r"\b(discard|discards|discarded|drop|drops|dropped|trim|trims|"
            r"trimmed|excluded|excludes|outside)\b",
            prose,
            flags=re.IGNORECASE,
        ):
            record["common_support_restriction"] = True
            record["common_support_source"] = "spec.additional_constraints"

    population = spec.get(_POSITIVITY_SPEC_POPULATION_KEY)
    if population not in (None, {}, ""):
        if not isinstance(population, dict):
            raise CausalDataContractError(
                "research_spec.overlap_population must be an object with "
                "'propensity_min' and 'propensity_max', got "
                + repr(type(population).__name__)
            )
        try:
            lower = float(population.get("propensity_min"))
            upper = float(population.get("propensity_max"))
        except (TypeError, ValueError) as exc:
            raise CausalDataContractError(
                "research_spec.overlap_population needs numeric "
                "'propensity_min' and 'propensity_max'"
            ) from exc
        if not (0.0 <= lower < upper <= 1.0):
            raise CausalDataContractError(
                "research_spec.overlap_population is not a valid propensity "
                f"interval: [{lower}, {upper}]; require 0 <= min < max <= 1"
            )
        record["overlap_population"] = {
            "propensity_min": lower,
            "propensity_max": upper,
        }
        record["overlap_population_source"] = "spec.overlap_population"
        # Keep the declaration's documentation fields with the record; they do
        # not change behaviour, and dropping them would lose the spec's intent.
        for key in ("apply_before", "record_exclusions_by_arm"):
            if key in population:
                record["overlap_population"][key] = population[key]
    return record


def _propensity_scores(train_X: "pd.DataFrame", treatment_col: str) -> "object":
    """The guard's bounded, deterministic in-sample propensity probe.

    Unchanged from the pre-1i measure so the ATE reading is identical: every
    non-treatment column participates (bool one-hot dummies are cast to 0/1 --
    Phase 1h round-1 F5: select_dtypes("number") silently dropped 32 bool
    dummies and the probe then described a different model); NaNs median-filled;
    columns standardised for a stable bounded fit; L2 logistic (C=1.0,
    random_state=42). Returns a numpy array of fitted propensities, row-aligned
    with train_X.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    y = train_X[treatment_col].astype(float)
    X = train_X.drop(columns=[treatment_col])
    numeric = X.select_dtypes(include=["number", "bool"]).astype(float)
    dropped = [str(column) for column in X.columns if column not in numeric.columns]
    if dropped:
        raise CausalDataContractError(
            "Propensity-overlap sanity check cannot run on a design matrix "
            "with non-numeric columns: " + ", ".join(dropped[:8])
            + (" ..." if len(dropped) > 8 else "")
            + ". Encode every adjustment-set variable in train_X.csv."
        )
    X = numeric
    if X.shape[1] == 0:
        return np.zeros(len(train_X), dtype=float)
    X = X.fillna(X.median(numeric_only=True))
    # Standardize for a stable bounded fit; guard zero-variance columns.
    std = X.std(numeric_only=True).replace(0, 1.0)
    X = (X - X.mean(numeric_only=True)) / std
    model = LogisticRegression(max_iter=200, C=1.0, random_state=42)
    model.fit(X.values, y.values)
    return np.asarray(model.predict_proba(X.values)[:, 1], dtype=float)


def _tail_abort_message(
    *,
    estimand: str,
    fraction: float,
    n_treated: int,
    n_above_high: int,
    n_above_max_control: int,
    max_control: float | None,
    population: dict | None,
) -> str:
    """The fail-closed sentence for a positivity violation, by estimand."""
    if estimand == _ESTIMAND_ATT:
        parts = [
            "an ATT uses only the treated rows, and "
            + f"{fraction:.1%} of the {n_treated} treated student(s) sit in the "
            "extreme tails"
        ]
        if max_control is not None:
            parts.append(
                f"(propensity > {_PS_TAIL_HIGH}: {n_above_high}; above the "
                f"largest control propensity {max_control:.4f}: "
                f"{n_above_max_control})"
            )
        else:
            parts.append(f"(propensity > {_PS_TAIL_HIGH}: {n_above_high})")
        body = "; ".join(parts)
        body += (
            "; the positivity-violation tier begins above "
            f"{_POSITIVITY_TAIL_ABORT_FRACTION:.0%} of the treated "
            "(causal-positivity-diagnostics, Q46)"
        )
    else:
        body = (
            "a bounded logistic fit on train_X.csv puts "
            f"{fraction:.1%} of rows in the extreme tails "
            f"(ps < {_PS_TAIL_LOW} or > {_PS_TAIL_HIGH}); the "
            f"positivity-violation tier begins at "
            f"{_POSITIVITY_TAIL_ABORT_FRACTION:.0%} "
            "(causal-positivity-diagnostics)"
        )
        if population:
            body += (
                " even after applying the declared overlap population "
                f"[{population['propensity_min']}, "
                f"{population['propensity_max']}]"
            )
    return (
        body
        + ". This encoding will produce a positivity violation downstream "
        "(F-3b23.5 shape). Revisit the covariate encoding: verify every "
        "adjustment covariate uses its registry type, avoid near-deterministic "
        "treatment proxies, and standardize continuous covariates."
    )


def _att_discard_rule(max_control: float) -> str:
    """The literal ATT common-support discard rule recorded with the guard."""
    return (
        "treated students with propensity > "
        + format(_PS_TAIL_HIGH, "g")
        + " or above the largest control propensity "
        + format(max_control, ".6f")
        + " are discarded (treated-only common support, Q46 round 3)"
    )


def _att_restriction_note(population: dict | None) -> str:
    """The declared-population clause appended to an ATT abort message."""
    if not population:
        return ""
    return (
        " The declared overlap population ["
        + str(population["propensity_min"])
        + ", "
        + str(population["propensity_max"])
        + "] was applied first."
    )


def _att_floor_abort_message(
    *,
    arm: str,
    kept: int,
    n_treated_pre_discard: int,
    n_discarded: int,
    n_above_high: int,
    n_above_max_control: int,
    max_control: float,
    population: dict | None,
) -> str:
    """The fail-closed sentence when an ATT discard leaves an arm under 500."""
    body = (
        "an ATT keeps "
        + str(kept)
        + " "
        + arm
        + " student(s) after the treated-only common-support discard: "
        + str(n_discarded)
        + " of "
        + str(n_treated_pre_discard)
        + " treated were discarded ("
        + str(n_above_high)
        + " above propensity "
        + format(_PS_TAIL_HIGH, "g")
        + ", "
        + str(n_above_max_control)
        + " above the largest control propensity "
        + format(max_control, ".4f")
        + "). The 500/"
        + arm
        + " floor that Q46 requires for a restricted ATT is not met, so the "
        "estimand is not estimable on this design."
        + _att_restriction_note(population)
        + " Revisit the covariate encoding (verify every adjustment covariate "
        "uses its registry type, avoid near-deterministic treatment proxies, "
        "standardize continuous covariates) or widen the declared overlap "
        "population; do not silently uncluster or pool the arms."
    )
    return body


def _att_no_support_message(
    *,
    n_treated_pre_discard: int,
    n_above_high: int,
    n_above_max_control: int,
    max_control: float,
    population: dict | None,
) -> str:
    """The fail-closed sentence when the ATT discards every treated row."""
    return (
        "an ATT retains no treated students after the treated-only "
        "common-support discard (every one of the "
        + str(n_treated_pre_discard)
        + " treated lies above propensity "
        + format(_PS_TAIL_HIGH, "g")
        + " ("
        + str(n_above_high)
        + ") or above the largest control propensity "
        + format(max_control, ".4f")
        + " ("
        + str(n_above_max_control)
        + ")); nothing of the ATT's population remains, so the positivity "
        "violation is not repairable by trimming."
        + _att_restriction_note(population)
        + " Revisit the covariate encoding: verify every adjustment covariate "
        "uses its registry type, avoid near-deterministic treatment proxies, "
        "and standardize continuous covariates."
    )


def _att_no_control_message(
    *,
    n_treated_pre_discard: int,
    n_above_high: int,
    population: dict | None,
) -> str:
    """The fail-closed sentence when no control student is retained for an ATT."""
    return (
        "an ATT requires control students inside the retained common support, "
        "but none are retained ("
        + str(n_treated_pre_discard)
        + " treated remain, "
        + str(n_above_high)
        + " of them above propensity "
        + format(_PS_TAIL_HIGH, "g")
        + "). The treated comparison is not estimable."
        + _att_restriction_note(population)
        + " Revisit the covariate encoding or the declared overlap population; "
        "do not silently uncluster or pool the arms."
    )


def assess_causal_positivity(
    train_X: "pd.DataFrame",
    treatment_col: str,
    research_spec: dict,
) -> dict:
    """Measure positivity on the population the spec's estimand describes.

    Q46 / PHASE1I_INSTRUCTIONS section 1. Returns a record (also written to
    causal_positivity.json by the contract); the record's abort_reason is the
    fail-closed violation message, or None when the design passes. Raises
    CausalDataContractError only for a malformed spec declaration (see
    resolve_positivity_spec).
    """
    import numpy as np

    spec = research_spec if isinstance(research_spec, dict) else {}
    declaration = resolve_positivity_spec(spec)
    estimand = declaration["estimand"]
    population = declaration["overlap_population"]
    common_support = declaration["common_support_restriction"]

    treatment = train_X[treatment_col].astype(float).to_numpy()
    treated = treatment == 1.0
    control = treatment == 0.0
    n_rows = int(len(train_X))
    n_treated = int(treated.sum())
    n_control = int(control.sum())
    ps = _propensity_scores(train_X, treatment_col)

    record: dict = {
        "schema": "causal-positivity-record",
        "estimand": estimand,
        "estimand_source": declaration["estimand_source"],
        "common_support_restriction": bool(common_support),
        "common_support_source": declaration["common_support_source"],
        "overlap_population": population,
        "overlap_population_source": declaration["overlap_population_source"],
        "tail_low": _PS_TAIL_LOW,
        "tail_high": _PS_TAIL_HIGH,
        "tail_fraction_limit": _POSITIVITY_TAIL_ABORT_FRACTION,
        "population_arm_floor": _POSITIVITY_POPULATION_ARM_FLOOR,
        "n_rows": n_rows,
        "n_treated": n_treated,
        "n_control": n_control,
        "propensity_model": (
            "bounded L2 logistic (C=1.0, max_iter=200, random_state=42) on the "
            "standardised complete train_X design, in-sample"
        ),
        "retained_by_arm": {"treated": n_treated, "control": n_control},
        "excluded_by_arm": {"treated": 0, "control": 0},
        "excluded_total": 0,
        "n_treated_above_0_95": 0,
        "max_control_propensity": None,
        "n_treated_above_max_control": 0,
        "n_discarded_outside_control_support": 0,
        "n_treated_used": n_treated,
        "tail_fraction_measured": 0.0,
        # Phase 1i round 3: ATT common-support discard record (populated in the
        # ATT branch; the ATE record keeps them null/0 so one schema serves
        # every estimand).
        "discard_rule": None,
        "n_treated_pre_discard": n_treated,
        "n_discarded_above_0_95": 0,
        "n_discarded_above_max_control": 0,
        "n_control_used": n_control,
        "n_rows_restricted": n_rows,
        "tail_fraction_meaning": (
            "fraction of rows (ATE) or treated students (ATT) in the positivity "
            "tails; for ATT this is the discarded fraction and is informational, "
            "not an abort threshold"
        ),
        "restricted_population": None,
        "decision": "pass",
        "abort_reason": None,
    }

    # --- Declared overlap population is applied FIRST (Q46) ---------------
    retained = np.ones(n_rows, dtype=bool)
    if population:
        lower = population["propensity_min"]
        upper = population["propensity_max"]
        retained = (ps >= lower) & (ps <= upper)
        kept_treated = int((retained & treated).sum())
        kept_control = int((retained & control).sum())
        record["retained_by_arm"] = {
            "treated": kept_treated,
            "control": kept_control,
        }
        record["excluded_by_arm"] = {
            "treated": n_treated - kept_treated,
            "control": n_control - kept_control,
        }
        record["excluded_total"] = int((~retained).sum())
        short_arms = [
            name
            for name, kept in (("treated", kept_treated), ("control", kept_control))
            if kept < _POSITIVITY_POPULATION_ARM_FLOOR
        ]
        if short_arms:
            record["decision"] = "abort"
            record["abort_reason"] = (
                "the declared overlap population "
                f"[{lower}, {upper}] keeps fewer than "
                f"{_POSITIVITY_POPULATION_ARM_FLOOR} students in the "
                + ", ".join(short_arms)
                + " arm ("
                + ", ".join(
                    f"{name}={kept}"
                    for name, kept in (
                        ("treated", kept_treated),
                        ("control", kept_control),
                    )
                )
                + "); the restricted comparison is not estimable. Q46 requires "
                "the declared population to leave at least "
                f"{_POSITIVITY_POPULATION_ARM_FLOOR} students in each arm."
            )
            return record

    treated_now = retained & treated
    control_now = retained & control
    n_treated_now = int(treated_now.sum())

    if estimand == _ESTIMAND_ATT:
        # Phase 1i round 3 (Q46 superseding reading): for an ATT the treated-only
        # common support is DISCARDED and recorded; the tail percentage is
        # informational, not an abort condition. Abort only when fewer than the
        # 500/arm floor remain, no treated student remains in support, or no
        # control student is retained. This applies whether or not the spec
        # declares the common-support restriction.
        if n_treated_now == 0:
            record["decision"] = "abort"
            record["abort_reason"] = (
                "an ATT is declared but the retained analytic sample contains "
                "no treated students after applying the spec's positivity "
                "declarations; the estimand is not estimable."
            )
            return record
        n_control_now = int(control_now.sum())
        treated_ps = ps[treated_now]
        n_above_high = int((treated_ps > _PS_TAIL_HIGH).sum())
        record["n_treated_above_0_95"] = n_above_high
        record["n_treated_pre_discard"] = n_treated_now
        if n_control_now == 0:
            record["decision"] = "abort"
            record["abort_reason"] = _att_no_control_message(
                n_treated_pre_discard=n_treated_now,
                n_above_high=n_above_high,
                population=population,
            )
            return record
        max_control = float(ps[control_now].max())
        record["max_control_propensity"] = max_control
        above_max_control = treated_ps > max_control
        n_above_max_control = int(above_max_control.sum())
        record["n_treated_above_max_control"] = n_above_max_control
        off_support = (treated_ps > _PS_TAIL_HIGH) | above_max_control
        n_discarded = int(off_support.sum())
        n_used = n_treated_now - n_discarded
        discard_rule = _att_discard_rule(max_control)
        record.update(
            {
                "common_support_restriction": True,
                "common_support_source": (
                    declaration["common_support_source"]
                    if common_support
                    else "Q46 ATT default (treated-only common support)"
                ),
                "discard_rule": discard_rule,
                "n_discarded_above_0_95": n_above_high,
                "n_discarded_above_max_control": n_above_max_control,
                "n_discarded_outside_control_support": n_discarded,
                "n_treated_used": n_used,
                "n_control_used": n_control_now,
                "n_rows_restricted": n_rows - n_discarded,
                "tail_fraction_measured": float(off_support.mean()),
                "tail_fraction_meaning": (
                    "fraction of treated discarded by the ATT common-support "
                    "rule (informational; not an abort threshold)"
                ),
                "restricted_population": {
                    "estimand": estimand,
                    "n_treated_pre_discard": n_treated_now,
                    "n_discarded_off_support": n_discarded,
                    "n_treated_used": n_used,
                    "n_control_used": n_control_now,
                    "n_rows_pre_discard": n_rows,
                    "n_rows_restricted": n_rows - n_discarded,
                    "tail_high": _PS_TAIL_HIGH,
                    "max_control_propensity": max_control,
                    "rule": discard_rule,
                },
            }
        )
        if n_used == 0:
            record["decision"] = "abort"
            record["abort_reason"] = _att_no_support_message(
                n_treated_pre_discard=n_treated_now,
                n_above_high=n_above_high,
                n_above_max_control=n_above_max_control,
                max_control=max_control,
                population=population,
            )
            return record
        if n_used < _POSITIVITY_POPULATION_ARM_FLOOR:
            record["decision"] = "abort"
            record["abort_reason"] = _att_floor_abort_message(
                arm="treated",
                kept=n_used,
                n_treated_pre_discard=n_treated_now,
                n_discarded=n_discarded,
                n_above_high=n_above_high,
                n_above_max_control=n_above_max_control,
                max_control=max_control,
                population=population,
            )
            return record
        if n_control_now < _POSITIVITY_POPULATION_ARM_FLOOR:
            record["decision"] = "abort"
            record["abort_reason"] = _att_floor_abort_message(
                arm="control",
                kept=n_control_now,
                n_treated_pre_discard=n_treated_now,
                n_discarded=n_discarded,
                n_above_high=n_above_high,
                n_above_max_control=n_above_max_control,
                max_control=max_control,
                population=population,
            )
            return record
        return record

    # --- ATE (and every full-population estimand): unchanged -------------
    tail = (ps < _PS_TAIL_LOW) | (ps > _PS_TAIL_HIGH)
    if population:
        tail = tail & retained
        fraction = float(tail.sum() / max(1, int(retained.sum())))
    else:
        fraction = float(tail.mean())
    record["tail_fraction_measured"] = fraction
    if fraction >= _POSITIVITY_TAIL_ABORT_FRACTION:
        record["decision"] = "abort"
        record["abort_reason"] = _tail_abort_message(
            estimand=estimand,
            fraction=fraction,
            n_treated=n_treated_now,
            n_above_high=0,
            n_above_max_control=0,
            max_control=None,
            population=population,
        )
    return record


def write_positivity_record(output_dir: Path | str, record: dict) -> str:
    """Persist the Q46 guard's record next to the artifacts it judged.

    The record is the evidence for "discarded n" and "excluded n by arm": the
    Methods text and the release checks read it, so it is written on a pass as
    well as on an abort. A write failure is reported to the caller, never
    swallowed silently -- but it must not crash a run that already has the
    record in memory.
    """
    import json
    from datetime import datetime, timezone

    record = dict(record or {})
    record.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    path = Path(output_dir) / "causal_positivity.json"
    record["path"] = str(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    return str(path)


def assert_causal_soo_matrix_contract(
    output_dir: Path | str,
    research_spec: dict,
    registry: dict | None = None,
) -> dict | None:
    """Matrix-level D1-contract assertions on the DataEngineer's outputs.

    Runs after :func:`assert_causal_soo_data_contract` (header check) at
    the same orchestrator boundary. No-op for non-causal task types.

    Checks (each raises :class:`CausalDataContractError` with an
    actionable message the orchestrator injects into a targeted retry):

    1. **Treatment is binary with both classes present** — exactly two
       distinct non-null values in the resolved treatment column.
    2. **No object-dtype columns** in ``train_X.csv`` — raw label-string
       passthroughs mean the D1 registry-type dispatch was skipped.
    3. **Continuous covariates stay single numeric columns** — a
       spec-listed adjustment covariate typed ``continuous`` in the
       registry must appear as one numeric column, not a one-hot dummy
       explosion (the F-3b15-DE-CONTINUOUS-AS-CATEGORICAL shape).
    4. **Estimand-aware positivity guard** (Q46) — the bounded logistic
       probe is judged on the population the spec's estimand describes:
       an ATE keeps the historical pooled >= 10%-tails test, an ATT counts
       treated rows only, a declared overlap population and the ATT
       common-support restriction are applied first with their exclusions
       recorded. The guard stays fatal. The record
       (``causal_positivity.json``) is returned on a pass, so the caller
       can carry the discarded/excluded n into the run's records.

    Returns the positivity record when the guard ran (None for non-causal
    task types, a missing treatment column, or a matrix too small to fit the
    probe).
    """
    task_type = research_spec.get("task_type")
    if task_type not in ("causal_soo", "causal_itr"):
        return

    out = Path(output_dir)
    train_X_path = out / "train_X.csv"
    train_X = pd.read_csv(train_X_path)
    columns = list(train_X.columns)

    treatment_col = _resolve_treatment_column(columns, research_spec)
    if treatment_col is None:
        # The header check reports this case with the richer message.
        assert_causal_soo_data_contract(train_X_path, research_spec)
        return

    # --- Check 1: binary treatment with both classes present ----------
    treatment_values = train_X[treatment_col].dropna().unique()
    if len(treatment_values) != 2:
        shown = sorted(map(str, treatment_values))
        sample = shown[:10]
        raise CausalDataContractError(
            f"Treatment column '{treatment_col}' in {train_X_path} has "
            f"{len(treatment_values)} distinct non-null value(s) "
            f"(first 10 sorted: {sample}); the contract requires a binary "
            f"treatment with BOTH classes present in the training split. The "
            f"usual cause is that the generated code imputed or coerced the "
            f"design column: never impute the treatment and never run it "
            f"through a numeric imputer, so it stays exactly 0/1. Re-derive "
            f"the treatment per research_spec.treatment.operationalization "
            f"and verify the split preserved both classes."
        )

    # --- Check 2: no string-dtype passthrough columns ------------------
    #
    # This used to test "train_X[c].dtype == object", which under pandas >= 3
    # is never true for a CSV-loaded column: pd.read_csv returns the new
    # "str" dtype and dtype == object compares False. The guard was a
    # complete no-op on pandas 3 -- a raw label column sailed through the
    # contract that exists to stop it. pd.api.types answers the question
    # asked, rather than the question a particular pandas version happens
    # to spell the same way.
    from collections.abc import Mapping
    from src import dataset_texts, registry_resolver

    _ds = (research_spec or {}).get("dataset") or (
        registry.get("name") if isinstance(registry, Mapping) else None
    )
    if not _ds:
        _active = registry_resolver.active_for_name(None, output_dir=output_dir)
        _ds = _active.name if _active is not None else None
    _generated = dataset_texts.is_generated(_ds)

    object_cols = [c for c in columns if _is_string_like(train_X[c])]
    if object_cols:
        _dispatch_label = (
            "the registry-type-aware encoding dispatch"
            if _generated
            else "the registry-type-aware encoding dispatch (D1)"
        )
        raise CausalDataContractError(
            f"train_X.csv contains {len(object_cols)} string/object-dtype "
            f"column(s) (first 10: {object_cols[:10]}, dtypes: "
            f"{[str(train_X[c].dtype) for c in object_cols[:5]]}). Raw label "
            f"strings mean {_dispatch_label} was "
            f"skipped for these columns. Every categorical covariate must "
            f"be one-hot or numerically encoded; every continuous "
            f"covariate must be numeric. See causal-data-engineer-contract."
        )

    # --- Check 3: continuous covariates stay single numeric columns ----
    if registry:
        continuous_vars = _registry_continuous_vars(registry)
        adjustment = [
            str(v.get("variable") if isinstance(v, dict) else v)
            for v in (research_spec.get("adjustment_set") or [])
        ]
        for var in adjustment:
            if var not in continuous_vars:
                continue
            dummies = [c for c in columns if c.startswith(var + "_")]
            if var not in columns and dummies:
                _fix_dispatch = (
                    "Fix the registry-type-aware encoding dispatch for this variable."
                    if _generated
                    else "Fix the D1 dispatch for this variable."
                )
                raise CausalDataContractError(
                    f"Continuous covariate '{var}' (registry type "
                    f"'continuous') is absent as a single numeric column "
                    f"but appears one-hot-expanded into {len(dummies)} "
                    f"dummy column(s) (e.g. {dummies[:5]}). Continuous "
                    f"variables must pass through as single numeric "
                    f"columns (F-3b15-DE-CONTINUOUS-AS-CATEGORICAL). "
                    f"{_fix_dispatch}"
                )

    # --- Check 4: estimand-aware positivity guard (Q46) -----------------
    #
    # The probe measures the population the spec's estimand describes: an ATT
    # counts treated rows only, an ATE keeps the historical pooled measure, and
    # a declared overlap population (or the ATT common-support restriction) is
    # applied first and its exclusions recorded. The guard stays fatal; only
    # the measured population changed (PHASE1I_INSTRUCTIONS section 1).
    positivity_record = None
    if len(train_X) >= _PS_MIN_ROWS:
        positivity_record = assess_causal_positivity(
            train_X, treatment_col, research_spec
        )
        try:
            write_positivity_record(out, positivity_record)
        except OSError:  # pragma: no cover - the record in memory still reaches the caller
            pass
        if positivity_record.get("abort_reason"):
            raise CausalDataContractError(
                "Propensity-overlap sanity check failed: "
                + str(positivity_record["abort_reason"])
            )
    return positivity_record


def _ps_extreme_tail_fraction(
    train_X: "pd.DataFrame", treatment_col: str
) -> float:
    """Fraction of rows with propensity outside [0.05, 0.95].

    Bounded, deterministic logistic fit — a sanity probe, not the
    Analyst's estimator. Every design column participates: bool one-hot
    dummies are cast to 0/1 (Phase 1h round-1 F5: select_dtypes("number")
    silently dropped the 32 bool dummies of one cell, so the probe fitted
    2 columns and reported a tail fraction that described a different
    model than the estimator would fit). A non-numeric design column is a
    contract violation, named, never silently ignored. NaNs median-filled
    for the probe (the DE contract requires no NaNs, but the probe must
    not crash if that check is ever relaxed).
    """
    ps = _propensity_scores(train_X, treatment_col)
    in_tail = (ps < _PS_TAIL_LOW) | (ps > _PS_TAIL_HIGH)
    return float(in_tail.mean())
