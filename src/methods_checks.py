"""Phase 1d section 4 deterministic methods checks (F19-F23).

Reads the run's generated analysis code and artifacts as TEXT and reports
findings. It never executes generated code on the host; the only code it
touches is the text of the generated files. The fact derivation lives in
src.methods_quality.prediction_methods_facts, so the review packet and this
checker cannot disagree.

Stable API:

    run_methods_checks(output_dir, *, config=None, spec=None) -> dict

        {
          "findings": [{"code", "severity", "message", "where"}, ...],
          "counts": {"critical": n, "major": n, "minor": n, "total": n},
          "ok": bool,
          "codes": [...],
        }

Codes reported here are the Phase 1d section 4 ones plus two supporting
facts named in the ITR triage:

* MISSING_SUBGROUP_CI -- an estimable subgroup cell has no interval (F19)
* MISSING_SUBGROUP_N_POSITIVE -- a cell does not report how many positives it
  has (F19; a cell with n_positive < 10 is not estimable)
* NOT_ESTIMABLE_CLAIMED -- a subgroup difference is claimed from a cell with
  fewer than 10 positives, or a non-estimable cell is quoted (F19)
* ABSENT_CLASS_WEIGHT -- an imbalanced classification model without
  scale_pos_weight/class_weight and without an effective global resampling
  step (F20)
* CALIBRATION_NO_SKILL_SCORE -- Brier/probability metrics reported without the
  Brier skill score against the base rate (F21)
* CALIBRATION_NOT_RECALIBRATED_WITH_WEIGHTS -- class weights were used and no
  training-data recalibration is reported (F21)
* PREPROCESSING_FIT_ON_FULL_DATA -- a scaler/imputer/resampler fitted before
  the train/test split or on the full frame (section 4.4)
* SHAP_ARRAY_SHAPE_UNHANDLED -- raw shap_values call or a copied helper that
  does not handle the (n, p, 2) binary-forest output (F23)
* SAMPLE_ACCOUNTING_MISMATCH -- analytic_n and n_train+n_test disagree, or
  class-balance counts describe the test set rather than the analytic sample
  (ITR triage)
* NON_MANIPULABLE_EXPOSURE -- a causal spec treats a non-manipulable
  construct / derived cutpoint as a treatment without declaring a
  hypothetical-intervention estimand (ITR triage)

Phase 1e section 6.4 adds three deterministic claim rules. They are
manuscript-content findings produced here, so the gate track can promote them
through release.py; this module never edits release.py:

* E_VALUE_SEMANTICS -- an E-value is discussed without the standard
  interpretation template, or is used as a fragility verdict (for example
  "the E-value of 1.06 indicates the null is fragile to even weak unmeasured
  confounding", LSAR triage I3). The canonical template is E_VALUE_TEMPLATE.
* WELL_ESTIMATED_WITHOUT_EQUIVALENCE_BOUND -- the manuscript says an estimate
  is "well-estimated" / "precisely estimated" but results.json records no
  equivalence bound (TOST / SESOI / equivalence margin). Report the bound and
  the equivalence result, or reword to the interval and the largest effect it
  excludes.
* EXCLUDED_EFFECT_NOT_FROM_PRIMARY -- the manuscript states the largest effect
  its interval excludes from "the interval" generically, from a secondary
  estimator, or with a bound the pre-specified primary estimator's CI does not
  support. The bound must come from the primary estimator's own keys.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Optional

from src.methods_quality import (
    _load_json,
    prediction_methods_facts,
)

DEFAULT_CONFIG: dict[str, Any] = {
    "subgroup": {"min_positive": 10, "min_n": 10},
    "imbalance_threshold": 0.2,
    "check_manuscript_claims": True,
}

SEVERITY: dict[str, str] = {
    "MISSING_SUBGROUP_CI": "major",
    "MISSING_SUBGROUP_N_POSITIVE": "minor",
    "NOT_ESTIMABLE_CLAIMED": "critical",
    "ABSENT_CLASS_WEIGHT": "major",
    "CALIBRATION_NO_SKILL_SCORE": "major",
    "CALIBRATION_NOT_RECALIBRATED_WITH_WEIGHTS": "major",
    "PREPROCESSING_FIT_ON_FULL_DATA": "critical",
    "SHAP_ARRAY_SHAPE_UNHANDLED": "major",
    "SAMPLE_ACCOUNTING_MISMATCH": "major",
    "NON_MANIPULABLE_EXPOSURE": "major",
    "E_VALUE_SEMANTICS": "major",
    "WELL_ESTIMATED_WITHOUT_EQUIVALENCE_BOUND": "major",
    "EXCLUDED_EFFECT_NOT_FROM_PRIMARY": "major",
}

# ---------------------------------------------------------------------------
# Phase 1e section 6.4: claim-rule templates
# ---------------------------------------------------------------------------

#: The standard E-value interpretation (VanderWeele & Ding 2017), in the form
#: a manuscript sentence must be able to reproduce. The check below requires
#: the "minimum strength ... unmeasured confounding ... risk-ratio scale"
#: semantics to appear when an E-value is discussed, and rejects the
#: fragility reading of a null result.
E_VALUE_TEMPLATE = (
    "E-value: the minimum strength of association, on the risk-ratio scale, "
    "that an unmeasured confounder would need to have with BOTH the treatment "
    "and the outcome, conditional on the measured covariates, to explain away "
    "the estimate - and, separately, the limit of its 95% confidence interval. "
    "It is a sensitivity quantity, not a verdict that a result is fragile. For "
    "an interval that includes the null, the E-value for that interval limit "
    "is 1, and the estimate must not be described as 'fragile to even weak "
    "unmeasured confounding' on that basis. Report the point and interval "
    "E-values and state what strength of unmeasured confounding would be "
    "needed to explain away the result."
)

#: What a "well-estimated" / "precisely estimated" claim needs in results.
EQUIVALENCE_BOUND_TEMPLATE = (
    "A 'well-estimated' or 'precisely estimated' claim needs a pre-specified "
    "equivalence bound e (the smallest effect size of interest) recorded in "
    "results and an equivalence (TOST) result: report the bound, the estimate, "
    "its 95% CI, and whether the CI lies wholly inside [-e, e]. Without a "
    "bound, describe the interval and the largest effect it excludes; do not "
    "call the estimate well-estimated or precisely estimated."
)

#: Where the largest excluded effect must come from.
EXCLUDED_EFFECT_TEMPLATE = (
    "The largest effect the interval excludes must be computed from the "
    "pre-specified primary estimator's keys (estimate, ci_lower, ci_upper), "
    "never from 'the interval' generically and never borrowed from a secondary "
    "estimator with a tighter interval. Name the primary estimator in the "
    "sentence."
)

#: E-value language that treats the statistic as a fragility verdict.
_E_VALUE_FRAGILITY_PHRASES = (
    "fragile",
    "fragility",
    "robust to even weak",
    "easily explained away",
    "explains away the null",
    "would be explained away by weak",
)

#: "This estimate is well determined" language that needs an equivalence bound.
_WELL_ESTIMATED_RE = re.compile(
    r"\b(?:well[\s-]?estimated|precisely[\s-]?estimated|precise(?:ly)?[\s-]?"
    r"(?:null|estimated)|well[\s-]?powered)\b",
    re.IGNORECASE,
)

#: Keys that record an equivalence bound somewhere in results/spec.
_EQUIVALENCE_KEY_RE = re.compile(
    r"(equivalen|\btost\b|smallest.{0,12}effect|\bsesoi\b|margin.{0,12}equivalen)",
    re.IGNORECASE,
)

_E_VALUE_RE = re.compile(r"\be[\s-]?values?\b", re.IGNORECASE)

_WORD_NUMBERS = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "half": 0.5,
}

#: "the interval excludes effects larger than B" style claims.
_EXCLUDED_BOUND_RE = re.compile(
    r"excludes?\s+(?:effects?\s+)?(?:that\s+are\s+)?(?:larger|greater|bigger)"
    r"\s+than\s+(?:roughly\s+|about\s+|approximately\s+|nearly\s+|over\s+)?"
    r"([a-z0-9]+(?:\.[0-9]+)?(?:\s+(?:percentage\s+)?points?)?)",
    re.IGNORECASE,
)

_CLAIM_WORDS = (
    "lower",
    "higher",
    "greater",
    "less",
    "worse",
    "better",
    "difference",
    "differences",
    "gap",
    "disparit",
    "unambiguous",
    "outperform",
    "more likely",
    "less likely",
)
_ATTRIBUTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "X1RACE": (
        "race",
        "ethnic",
        "black",
        "hispanic",
        "white",
        "asian",
        "american indian",
        "alaska native",
        "pacific islander",
        "multiracial",
    ),
    "X1SEX": ("sex", "gender", "male", "female"),
    "X1SES": ("ses", "socioeconomic", "income", "poor", "advantaged"),
    "X1PAREDU": ("parental education", "parent education", "parent edu"),
    "X1SESQ5": ("ses", "socioeconomic", "quintile"),
}


def _resolve_config(config: Optional[dict[str, Any]]) -> dict[str, Any]:
    resolved: dict[str, Any] = {
        "subgroup": {"min_positive": 10, "min_n": 10},
        "imbalance_threshold": 0.2,
        "check_manuscript_claims": True,
    }
    if isinstance(config, dict):
        for key, value in config.items():
            if key in resolved and isinstance(value, dict) and isinstance(
                resolved[key], dict
            ):
                resolved[key].update(value)
            elif key in resolved:
                resolved[key] = value
    return resolved


def _finding(code: str, message: str, where: str) -> dict[str, str]:
    return {
        "code": code,
        "severity": SEVERITY.get(code, "minor"),
        "message": message,
        "where": where,
    }


def _strip_latex(text: str) -> str:
    """Drop LaTeX commands but keep their braced content, for claim scanning."""
    if not text:
        return ""
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == chr(92):
            cursor = index + 1
            while cursor < length and (
                text[cursor].isalpha() or text[cursor] == "*"
            ):
                cursor += 1
            if cursor < length and text[cursor] == "{":
                depth = 1
                scan = cursor + 1
                while scan < length and depth > 0:
                    if text[scan] == "{":
                        depth += 1
                    elif text[scan] == "}":
                        depth -= 1
                    scan += 1
                out.append(" " + text[cursor + 1 : scan - 1] + " ")
                index = scan
                continue
            index = cursor
            continue
        if char in "{}":
            out.append(" ")
        else:
            out.append(char)
        index += 1
    return "".join(out)


def read_manuscript_text(output_dir: str) -> str:
    for name in ("paper.tex", "paper.tex.orig-latex"):
        path = os.path.join(output_dir, name)
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    return _strip_latex(fh.read())
            except OSError:
                continue
    return ""


_DECIMAL_DOT = "\x00"
_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "cf.",
    "vs.",
    "approx.",
    "no.",
    "fig.",
    "eq.",
    "al.",
    "dr.",
    "prof.",
)


def _sentences(text: str) -> list[str]:
    """Split text into sentences without breaking decimal numbers.

    The earlier splitter cut on every period, so "E-value of 1.06 indicates
    ..." became two sentences and sentence-level claim checks read half a
    claim. Decimal points are protected before splitting; common Latin
    abbreviations are protected too because a manuscript uses them in the
    same paragraphs as numbers.
    """
    if not text:
        return []
    normalised = " ".join(text.split())
    for abbreviation in _ABBREVIATIONS:
        normalised = normalised.replace(abbreviation, abbreviation.replace(".", _DECIMAL_DOT))
    normalised = re.sub(r"(\d)\.(\d)", lambda m: m.group(1) + _DECIMAL_DOT + m.group(2), normalised)
    sentences: list[str] = []
    current: list[str] = []
    for char in normalised:
        current.append(char)
        if char in ".!?":
            sentence = "".join(current).strip()
            if sentence:
                sentences.append(sentence)
            current = []
    tail = "".join(current).strip()
    if tail:
        sentences.append(tail)
    return [sentence.replace(_DECIMAL_DOT, ".") for sentence in sentences]


def _alpha_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    for char in text:
        if char.isalpha():
            current.append(char.lower())
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
    return tokens


def _attribute_words(attribute: str, level: str = "") -> set[str]:
    words = set(_ATTRIBUTE_KEYWORDS.get(attribute, ()))
    if level:
        for token in _alpha_tokens(level):
            if len(token) >= 4:
                words.add(token)
    return words


def _cells_to_evidence(cells: list[dict[str, Any]], limit: int = 6) -> str:
    parts = []
    for cell in cells[:limit]:
        n_positive = cell.get("n_positive")
        suffix = " (estimated from base rate)" if cell.get("n_positive_estimated") else ""
        parts.append(
            f"{cell.get('attribute')}={cell.get('level')} "
            f"(n={cell.get('n')}, n_positive={n_positive}{suffix})"
        )
    if len(cells) > limit:
        parts.append(f"(+{len(cells) - limit} more)")
    return "; ".join(parts)


def check_missing_subgroup_ci(
    facts: dict[str, Any], config: dict[str, Any]
) -> list[dict[str, str]]:
    subgroup = facts.get("subgroup") or {}
    cells = subgroup.get("cells") or []
    if not cells:
        return []
    findings: list[dict[str, str]] = []
    missing_ci = [
        cell for cell in cells if cell.get("estimable") and not cell.get("has_ci")
    ]
    if missing_ci:
        findings.append(
            _finding(
                "MISSING_SUBGROUP_CI",
                "Subgroup cells are reported without a 95% interval. Every "
                "estimable subgroup estimate needs n, n_positive and a bootstrap "
                "CI (cluster-aware when school ids exist); a comparison needs an "
                "interval for the difference. Cells: "
                + _cells_to_evidence(missing_ci),
                "results.json:subgroup_performance",
            )
        )
    missing_positive = [
        cell
        for cell in cells
        if cell.get("n_positive") is None or cell.get("n_positive_estimated")
    ]
    if missing_positive:
        findings.append(
            _finding(
                "MISSING_SUBGROUP_N_POSITIVE",
                "Subgroup cells do not report n_positive. AUC precision depends "
                "on the number of positive cases, not on n; without n_positive a "
                "reader cannot tell an estimable cell from a one-positive cell. "
                "Cells: " + _cells_to_evidence(missing_positive),
                "results.json:subgroup_performance",
            )
        )
    return findings


def check_not_estimable_claimed(
    facts: dict[str, Any],
    manuscript: str,
    config: dict[str, Any],
) -> list[dict[str, str]]:
    subgroup = facts.get("subgroup") or {}
    not_estimable = subgroup.get("not_estimable") or []
    if not not_estimable:
        return []
    findings: list[dict[str, str]] = []
    quoted = [
        cell
        for cell in not_estimable
        if isinstance(cell.get("metric"), (int, float))
    ]
    if quoted:
        findings.append(
            _finding(
                "NOT_ESTIMABLE_CLAIMED",
                "A subgroup cell with fewer than the minimum positive cases "
                "carries a point estimate that could be quoted: "
                + _cells_to_evidence(quoted),
                "results.json:subgroup_performance",
            )
        )
    if config.get("check_manuscript_claims") and manuscript:
        claims: list[str] = []
        for sentence in _sentences(manuscript):
            lowered = sentence.lower()
            if not any(word in lowered for word in _CLAIM_WORDS):
                continue
            for cell in not_estimable:
                words = _attribute_words(
                    str(cell.get("attribute") or ""), str(cell.get("level") or "")
                )
                if any(word and word in lowered for word in words):
                    claims.append(
                        f"cell {cell.get('attribute')}={cell.get('level')} "
                        f"(n={cell.get('n')}, n_positive={cell.get('n_positive')}) "
                        f"vs sentence: {sentence[:240]!r}"
                    )
                    break
        if claims:
            findings.append(
                _finding(
                    "NOT_ESTIMABLE_CLAIMED",
                    "The manuscript states or implies a subgroup difference from "
                    "a cell that is not estimable (n_positive < min_positive). "
                    "The abstract may state a direction only if the CI for the "
                    "difference excludes zero. Evidence: " + " | ".join(claims[:3]),
                    "paper.tex",
                )
            )
    return findings


def _minority_rate(data_report: dict[str, Any]) -> Optional[float]:
    balance = data_report.get("class_balance") or {}
    if isinstance(balance, dict):
        for key in ("class_1", "class_0"):
            try:
                value = float(balance.get(key))
            except (TypeError, ValueError):
                continue
            if 0.0 < value < 1.0:
                return min(value, 1.0 - value)
    return None


def check_absent_class_weight(
    facts: dict[str, Any], config: dict[str, Any]
) -> list[dict[str, str]]:
    class_weight = facts.get("class_weight") or {}
    unweighted = class_weight.get("unweighted_families") or []
    if not unweighted:
        return []
    resampling = class_weight.get("resampling") or {}
    if resampling.get("effective"):
        return []
    data_report = facts.get("data_report") or {}
    minority = _minority_rate(data_report)
    threshold = float(config.get("imbalance_threshold") or 0.2)
    imbalanced = bool(data_report.get("is_imbalanced"))
    if minority is not None and minority <= threshold:
        imbalanced = True
    if not imbalanced:
        return []
    families = class_weight.get("families") or {}
    locations = []
    for family in unweighted:
        entry = families.get(family) or {}
        files = entry.get("files") or []
        lines = entry.get("lines") or []
        if files:
            locations.append(
                f"{family} at {files[0]}" + (f":{lines[0]}" if lines else "")
            )
    return [
        _finding(
            "ABSENT_CLASS_WEIGHT",
            "An imbalanced classification model is fitted without its family's "
            "imbalance mechanism. Parity across models is the point: XGBoost "
            "needs scale_pos_weight, scikit-learn needs class_weight='balanced' "
            "(or a global resampling step that actually applied). Unweighted "
            "family/families: " + ", ".join(unweighted) + ".",
            "; ".join(locations) or "generated analysis code",
        )
    ]


def _brier_context(results: dict[str, Any], data_report: dict[str, Any]) -> str:
    calibration = results.get("calibration") or {}
    brier = calibration.get("brier") if isinstance(calibration, dict) else None
    if not isinstance(brier, (int, float)):
        return ""
    balance = data_report.get("class_balance") or {}
    base = None
    if isinstance(balance, dict):
        try:
            candidate = float(balance.get("class_1"))
            base = candidate if 0.0 < candidate < 1.0 else None
        except (TypeError, ValueError):
            base = None
    if base is None:
        return f" Brier={float(brier):.4f}."
    brier_base = base * (1.0 - base)
    bss = 1.0 - float(brier) / brier_base if brier_base > 0 else float("nan")
    return (
        f" Brier={float(brier):.4f} vs base-rate Brier={brier_base:.4f} "
        f"(BSS={bss:+.3f})."
    )


def check_calibration_no_skill(facts: dict[str, Any]) -> list[dict[str, str]]:
    calibration = facts.get("calibration") or {}
    if calibration.get("has_brier_skill_score"):
        return []
    if not calibration.get("calibration_reported") and not calibration.get(
        "brier_reported"
    ):
        return []
    context = _brier_context(
        facts.get("results") or {}, facts.get("data_report") or {}
    )
    return [
        _finding(
            "CALIBRATION_NO_SKILL_SCORE",
            "Probability-scale metrics are reported without the Brier skill "
            "score against the base-rate predictor, so a reader cannot tell "
            "whether the model beats a constant." + context,
            "results.json:calibration",
        )
    ]


def check_calibration_not_recalibrated(
    facts: dict[str, Any],
) -> list[dict[str, str]]:
    calibration = facts.get("calibration") or {}
    if not calibration.get("class_weights_used"):
        return []
    if calibration.get("recalibrated"):
        return []
    if not calibration.get("calibration_reported") and not calibration.get(
        "brier_reported"
    ):
        return []
    return [
        _finding(
            "CALIBRATION_NOT_RECALIBRATED_WITH_WEIGHTS",
            "Class weights were used, which distorts predicted probabilities, "
            "and no training-data recalibration (Platt/isotonic) is reported "
            "before the probability-scale metrics. Report both raw and "
            "calibrated versions, or recalibrate on training data only.",
            "results.json:calibration",
        )
    ]


def check_preprocessing_fit(facts: dict[str, Any]) -> list[dict[str, str]]:
    violations = (facts.get("preprocessing") or {}).get("violations") or []
    if not violations:
        return []
    first = violations[0]
    findings = [
        _finding(
            "PREPROCESSING_FIT_ON_FULL_DATA",
            "Preprocessing (imputation/scaling/resampling) is fitted on the full "
            "frame or before the train/test split. This leaks test information "
            "into training; fit on training data only and transform test with "
            f"the fitted object. First violation: {first.get('reason')}.",
            str(first.get("where") or "generated analysis code"),
        )
    ]
    for violation in violations[1:4]:
        findings.append(
            _finding(
                "PREPROCESSING_FIT_ON_FULL_DATA",
                "Preprocessing leak: " + str(violation.get("line", ""))[:180],
                str(violation.get("where")),
            )
        )
    return findings


def check_shap_array_shape(facts: dict[str, Any]) -> list[dict[str, str]]:
    shap = facts.get("shap") or {}
    findings: list[dict[str, str]] = []
    raw_calls = shap.get("raw_calls") or []
    if raw_calls:
        findings.append(
            _finding(
                "SHAP_ARRAY_SHAPE_UNHANDLED",
                "Generated code calls explainer.shap_values(...) directly instead "
                "of analysis_helpers.safe_shap_values. For a binary scikit-learn "
                "forest shap returns [class0, class1] or an (n, p, 2) array; a "
                "bare call has already crashed a released run and became its "
                "headline limitation (F23). Use the certified helper.",
                str(raw_calls[0].get("where") or "generated analysis code"),
            )
        )
    binary_forest = any(
        family in (facts.get("class_weight") or {}).get("families", {})
        for family in ("RandomForest", "XGBoost", "ExtraTrees")
    )
    if (
        shap.get("shap_used")
        and binary_forest
        and not shap.get("helper_has_3d_handling")
    ):
        failures = shap.get("failures") or []
        findings.append(
            _finding(
                "SHAP_ARRAY_SHAPE_UNHANDLED",
                "The copied analysis_helpers.safe_shap_values does not handle the "
                "(n, p, 2) binary-forest SHAP output (positive-class slice on the "
                "last axis). Update the repo helper and re-copy it into the run "
                "directory."
                + (
                    " Recorded failure: " + str(failures[0])[:240]
                    if failures
                    else ""
                ),
                "analysis_helpers.py:safe_shap_values",
            )
        )
    return findings


def check_sample_accounting(facts: dict[str, Any]) -> list[dict[str, str]]:
    accounting = facts.get("sample_accounting") or {}
    findings: list[dict[str, str]] = []
    if accounting.get("mismatch"):
        findings.append(
            _finding(
                "SAMPLE_ACCOUNTING_MISMATCH",
                "data_report.analytic_n does not equal n_train + n_test: "
                f"{accounting.get('analytic_n')} vs "
                f"{accounting.get('n_train')} + {accounting.get('n_test')} = "
                f"{accounting.get('split_sum')}. The analytic-sample size and the "
                "modelled sample are two different quantities; name each one.",
                "data_report.json",
            )
        )
    elif accounting.get("class_balance_wrong_sample"):
        findings.append(
            _finding(
                "SAMPLE_ACCOUNTING_MISMATCH",
                "class_balance counts sum to "
                f"{accounting.get('class_balance_count_sum')}, which is n_test, "
                f"not analytic_n ({accounting.get('analytic_n')}). Anything "
                "reading the class balance as the analytic sample's prevalence "
                "is reading the test set.",
                "data_report.json",
            )
        )
        findings[-1]["severity"] = "minor"
    return findings


def check_spec_soundness(facts: dict[str, Any]) -> list[dict[str, str]]:
    soundness = facts.get("spec_soundness") or {}
    if not soundness.get("requires_hypothetical_intervention"):
        return []
    return [
        _finding(
            "NON_MANIPULABLE_EXPOSURE",
            "The causal spec treats a non-manipulable construct or a derived "
            f"cutpoint ({soundness.get('treatment_variable') or 'exposure'}, "
            "operationalization="
            f"{soundness.get('operationalization') or 'unknown'}) "
            "as a treatment without declaring a hypothetical-intervention "
            "estimand. Declare a hypothetical_intervention block (intervention "
            "definition, target population, identification assumptions, "
            "estimand) or reframe the spec as prediction/associational "
            "heterogeneity.",
            "research_spec.json:treatment",
        )
    ]


# ---------------------------------------------------------------------------
# Phase 1e section 6.4: deterministic claim rules
# ---------------------------------------------------------------------------


def _trav(node: Any, path: str) -> Any:
    """Read a dotted path from a JSON tree, None when absent."""
    current: Any = node
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _walk_numeric_keys(
    node: Any, prefix: str = ""
) -> dict[str, float]:
    """Every numeric leaf in a JSON tree, keyed by its dotted path."""
    out: dict[str, float] = {}
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            out.update(_walk_numeric_keys(value, path))
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            out.update(_walk_numeric_keys(value, f"{prefix}.{index}"))
    elif isinstance(node, bool):
        return out
    elif isinstance(node, (int, float)):
        number = float(node)
        if not math.isnan(number) and number not in (float("inf"), float("-inf")):
            out[prefix] = number
    return out


def equivalence_bound_keys(
    results: Optional[dict[str, Any]], spec: Optional[dict[str, Any]] = None
) -> list[str]:
    """Key paths that record an equivalence bound (TOST / SESOI / margin).

    The claim rule does not require a particular name, only that SOME
    numeric equivalence bound is recorded for the run, so a manuscript can
    support a "well-estimated" claim. Returns the matching key paths.
    """
    found: list[str] = []
    for label, tree in (("results", results), ("spec", spec)):
        for path in _walk_numeric_keys(tree or {}):
            if _EQUIVALENCE_KEY_RE.search(path):
                found.append(f"{label}.{path}")
    return sorted(found)


def _row_interval(row: dict[str, Any]) -> Optional[tuple[float, float]]:
    """Read a 95% interval from an estimate row in its common shapes."""
    low = None
    high = None
    for low_key in ("ci_lower", "ci_low", "lower", "gain_ci_lower", "att_ci_lower"):
        if row.get(low_key) is not None:
            try:
                low = float(row[low_key])
            except (TypeError, ValueError):
                low = None
            if low is not None:
                break
    for high_key in ("ci_upper", "ci_high", "upper", "gain_ci_upper", "att_ci_upper"):
        if row.get(high_key) is not None:
            try:
                high = float(row[high_key])
            except (TypeError, ValueError):
                high = None
            if high is not None:
                break
    if low is None or high is None:
        ci = row.get("ci") or row.get("ci_95")
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            try:
                low, high = float(ci[0]), float(ci[1])
            except (TypeError, ValueError):
                return None
    if low is None or high is None:
        return None
    return low, high


def _estimate_rows(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    estimates = results.get("estimates")
    if not isinstance(estimates, dict):
        return {}
    return {
        str(name): row
        for name, row in estimates.items()
        if isinstance(row, dict) and _row_interval(row) is not None
    }


def primary_estimator(
    results: Optional[dict[str, Any]],
    spec: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """The pre-specified primary estimator and its interval, with its keys.

    Resolution order: spec.primary_analysis.method_id (Phase 1e locked-spec
    field), spec.primary_method, results.primary_analysis.method_id,
    results.primary_method. The method id indexes results.estimates; a single
    estimable estimate is used only as a labelled fallback. Returns
    {method_id, row, key_prefix, ci_lower, ci_upper, source, declared}.
    """
    results = results or {}
    spec = spec or {}
    estimates = _estimate_rows(results)
    declared_id = None
    source = ""
    for label, container in (
        ("spec.primary_analysis.method_id", spec.get("primary_analysis")),
        ("results.primary_analysis.method_id", results.get("primary_analysis")),
    ):
        if isinstance(container, dict):
            # Phase 1e locked specs use primary_analysis.method; the earlier
            # prototype used method_id. Read both deliberately.
            candidate = container.get("method_id") or container.get("method")
            if isinstance(candidate, str) and candidate.strip():
                declared_id = candidate.strip()
                source = label
                break
    if declared_id is None:
        for label, value in (
            ("spec.primary_method", spec.get("primary_method")),
            ("results.primary_method", results.get("primary_method")),
        ):
            if isinstance(value, str) and value.strip():
                declared_id = value.strip()
                source = label
                break
    if declared_id is not None and declared_id in estimates:
        row = estimates[declared_id]
        low, high = _row_interval(row)  # type: ignore[misc]
        return {
            "method_id": declared_id,
            "row": row,
            "key_prefix": f"results.estimates.{declared_id}",
            "ci_lower": low,
            "ci_upper": high,
            "source": source,
            "declared": True,
        }
    if len(estimates) == 1:
        method_id, row = next(iter(estimates.items()))
        low, high = _row_interval(row)  # type: ignore[misc]
        return {
            "method_id": method_id,
            "row": row,
            "key_prefix": f"results.estimates.{method_id}",
            "ci_lower": low,
            "ci_upper": high,
            "source": "inferred (the only estimable estimate)",
            "declared": False,
        }
    return {
        "method_id": declared_id,
        "row": None,
        "key_prefix": "",
        "ci_lower": None,
        "ci_upper": None,
        "source": source or "not declared",
        "declared": False,
    }


def _patch_primary_is_null(primary: dict[str, Any]) -> bool:
    """True when the primary estimator's interval includes the null."""
    low = primary.get("ci_lower")
    high = primary.get("ci_upper")
    if low is None or high is None:
        return False
    return float(low) <= 0.0 <= float(high)


def check_claim_e_value(
    results: Optional[dict[str, Any]],
    manuscript: str,
    spec: Optional[dict[str, Any]] = None,
) -> list[dict[str, str]]:
    """E-values carry the standard interpretation, from a template.

    Two observed manuscript facts are reported:
    * the E-value is described as a fragility verdict (forbidden; a null
      result is not "fragile to weak confounding" - the interval E-value is 1
      by definition when the interval includes the null);
    * the E-value is discussed without the standard "minimum strength of
      unmeasured confounding on the risk-ratio scale" semantics.
    """
    if not manuscript:
        return []
    sentences = [s for s in _sentences(manuscript) if _E_VALUE_RE.search(s)]
    if not sentences:
        return []
    findings: list[dict[str, str]] = []
    fragility = [
        sentence
        for sentence in sentences
        if any(phrase in sentence.lower() for phrase in _E_VALUE_FRAGILITY_PHRASES)
    ]
    primary = primary_estimator(results, spec)
    e_value_ci = _trav(results or {}, "sensitivity.e_value_ci")
    try:
        e_value_ci_value = float(e_value_ci) if e_value_ci is not None else None
    except (TypeError, ValueError):
        e_value_ci_value = None
    is_null = _patch_primary_is_null(primary) or (
        e_value_ci_value is not None and e_value_ci_value <= 1.0 + 1e-12
    )
    if fragility and is_null:
        null_note = (
            " The primary estimator's 95% interval includes the null, so the "
            "interval E-value is 1 and no fragility verdict is available."
        )
        findings.append(
            _finding(
                "E_VALUE_SEMANTICS",
                "The manuscript describes an E-value as a fragility verdict ("
                + fragility[0][:240]
                + ")."
                + null_note
                + " Use the standard interpretation from the template: "
                + E_VALUE_TEMPLATE,
                "paper.tex",
            )
        )
    has_template = any(
        "minimum strength" in sentence.lower()
        and (
            "unmeasured confound" in sentence.lower()
            or "confounding" in sentence.lower()
        )
        for sentence in sentences
    )
    if not has_template:
        findings.append(
            _finding(
                "E_VALUE_SEMANTICS",
                "An E-value is discussed without its standard interpretation. "
                "The E-value is the minimum strength of unmeasured confounding "
                "on the risk-ratio scale that could explain away the estimate "
                "(and the CI limit), not a test of fragility. Template: "
                + E_VALUE_TEMPLATE,
                "paper.tex",
            )
        )
    return findings


def check_claim_well_estimated(
    results: Optional[dict[str, Any]],
    manuscript: str,
    spec: Optional[dict[str, Any]] = None,
) -> list[dict[str, str]]:
    """A well/precisely-estimated claim requires an equivalence bound."""
    if not manuscript:
        return []
    claims = [
        sentence
        for sentence in _sentences(manuscript)
        if _WELL_ESTIMATED_RE.search(sentence)
    ]
    if not claims:
        return []
    bounds = equivalence_bound_keys(results, spec)
    if bounds:
        return []
    primary = primary_estimator(results, spec)
    evidence = ""
    if primary.get("ci_lower") is not None and primary.get("ci_upper") is not None:
        evidence = (
            " The primary estimator ("
            + str(primary.get("method_id"))
            + ") reports a 95% CI of ["
            + str(primary.get("ci_lower"))
            + ", "
            + str(primary.get("ci_upper"))
            + "] ("
            + str(primary.get("key_prefix"))
            + "); state the largest effect that interval excludes instead."
        )
    return [
        _finding(
            "WELL_ESTIMATED_WITHOUT_EQUIVALENCE_BOUND",
            "The manuscript calls an estimate 'well-estimated' / 'precisely "
            "estimated' "
            + f"({len(claims)} sentence(s); first: {claims[0][:200]}) "
            "but results.json records no equivalence bound (no TOST / SESOI / "
            "equivalence margin key)." + evidence + " " + EQUIVALENCE_BOUND_TEMPLATE,
            "paper.tex",
        )
    ]


def _parse_bound_value(matched: str) -> Optional[float]:
    """Turn a matched quantity such as 'two percentage points' into a number.

    Percentage-point wording is divided by 100 because the analysis scale for
    a probability/ATE statement is a proportion. Other units are returned
    as-is; an unparseable quantity yields None and the check reports that it
    could not verify the bound rather than inventing one.
    """
    text = matched.strip().lower()
    number: Optional[float] = None
    try:
        number = float(text.split()[0])
    except (ValueError, IndexError):
        token = text.split()[0] if text.split() else ""
        number = _WORD_NUMBERS.get(token)
    if number is None:
        return None
    if "percentage point" in text or " percent" in text or " pp" in text:
        number = number / 100.0
    return number


def check_claim_excluded_effect(
    results: Optional[dict[str, Any]],
    manuscript: str,
    spec: Optional[dict[str, Any]] = None,
) -> list[dict[str, str]]:
    """The largest excluded effect must come from the primary estimator's keys.

    Reports a claim that states "the interval excludes effects larger than B"
    when (a) no primary estimator is declared and more than one estimate is
    estimable, (b) the pre-specified primary estimator's own CI contains
    effects larger than B (an overclaim), or (c) the claim states a magnitude
    without naming the estimator from a multi-estimator run.
    """
    if not manuscript:
        return []
    results = results or {}
    primary = primary_estimator(results, spec)
    estimable = _estimate_rows(results)
    findings: list[dict[str, str]] = []
    for sentence in _sentences(manuscript):
        match = _EXCLUDED_BOUND_RE.search(sentence)
        if not match:
            continue
        bound = _parse_bound_value(match.group(1))
        if bound is None:
            findings.append(
                _finding(
                    "EXCLUDED_EFFECT_NOT_FROM_PRIMARY",
                    "An excluded-effect claim could not be mapped to a numeric "
                    "bound, so it cannot be checked against the primary "
                    "estimator's CI: " + sentence[:240],
                    "paper.tex",
                )
            )
            continue
        if not primary.get("declared") and len(estimable) > 1:
            findings.append(
                _finding(
                    "EXCLUDED_EFFECT_NOT_FROM_PRIMARY",
                    "The manuscript states that the interval excludes effects "
                    f"larger than {bound:g}, but no primary estimator is "
                    "declared and "
                    + str(len(estimable))
                    + " estimates are estimable ("
                    + ", ".join(sorted(estimable))
                    + "). Declare the primary estimator in the spec and state "
                    "the bound from its keys. " + EXCLUDED_EFFECT_TEMPLATE,
                    "paper.tex",
                )
            )
            continue
        low = primary.get("ci_lower")
        high = primary.get("ci_upper")
        if low is None or high is None:
            findings.append(
                _finding(
                    "EXCLUDED_EFFECT_NOT_FROM_PRIMARY",
                    "The manuscript states that the interval excludes effects "
                    f"larger than {bound:g}, but the primary estimator's "
                    "ci_lower/ci_upper keys are missing or non-numeric, so the "
                    "bound cannot come from its keys. "
                    + EXCLUDED_EFFECT_TEMPLATE,
                    "paper.tex",
                )
            )
            continue
        excluded_magnitude = max(abs(float(low)), abs(float(high)))
        if bound < excluded_magnitude - 1e-12:
            findings.append(
                _finding(
                    "EXCLUDED_EFFECT_NOT_FROM_PRIMARY",
                    "Overclaimed excluded effect: the manuscript says the "
                    f"interval excludes effects larger than {bound:g}, but the "
                    f"primary estimator {primary.get('method_id')} has a 95% CI "
                    f"of [{low}, {high}] ("
                    f"{primary.get('key_prefix')}.ci_lower/ci_upper), which "
                    f"contains effects up to {excluded_magnitude:g}. The "
                    "largest excluded effect must be computed from the primary "
                    "estimator's keys. " + EXCLUDED_EFFECT_TEMPLATE,
                    "paper.tex",
                )
            )
    return findings


def claim_rule_findings(
    results: Optional[dict[str, Any]],
    manuscript: str,
    spec: Optional[dict[str, Any]] = None,
) -> list[dict[str, str]]:
    """All Phase 1e section 6.4 claim-rule findings, for the gate track."""
    findings: list[dict[str, str]] = []
    findings.extend(check_claim_e_value(results, manuscript, spec))
    findings.extend(check_claim_well_estimated(results, manuscript, spec))
    findings.extend(check_claim_excluded_effect(results, manuscript, spec))
    return findings


def run_methods_checks(
    output_dir: str,
    *,
    config: Optional[dict[str, Any]] = None,
    spec: Optional[dict[str, Any]] = None,
    write: bool = True,
) -> dict[str, Any]:
    """Run the deterministic section 4 checks on one completed run directory.

    Args:
        output_dir: The run directory (results.json, data_report.json,
            research_spec.json, generated code, paper.tex).
        config: Optional config overrides, e.g.
            {"subgroup": {"min_positive": 10}, "imbalance_threshold": 0.2}.
        spec: Optional research spec; loaded from research_spec.json otherwise.

    Returns:
        dict with findings, counts, ok and codes. Also writes
        methods_checks.json beside the artifacts (best effort; a write failure
        does not change the verdict).
    """
    resolved = _resolve_config(config)
    if spec is None:
        spec = _load_json(os.path.join(output_dir, "research_spec.json"))
    facts = prediction_methods_facts(
        output_dir, spec=spec if isinstance(spec, dict) else {}
    )
    manuscript = (
        read_manuscript_text(output_dir)
        if resolved.get("check_manuscript_claims")
        else ""
    )
    findings: list[dict[str, str]] = []
    findings.extend(check_missing_subgroup_ci(facts, resolved))
    findings.extend(check_not_estimable_claimed(facts, manuscript, resolved))
    findings.extend(check_absent_class_weight(facts, resolved))
    findings.extend(check_calibration_no_skill(facts))
    findings.extend(check_calibration_not_recalibrated(facts))
    findings.extend(check_preprocessing_fit(facts))
    findings.extend(check_shap_array_shape(facts))
    findings.extend(check_sample_accounting(facts))
    findings.extend(check_spec_soundness(facts))
    # Phase 1e section 6.4: deterministic claim rules over the finished
    # manuscript. The gate track maps the codes to release facts; this module
    # only produces them.
    findings.extend(
        claim_rule_findings(
            facts.get("results") or {},
            manuscript,
            spec if isinstance(spec, dict) else None,
        )
    )

    counts = {"critical": 0, "major": 0, "minor": 0}
    for finding in findings:
        severity = finding["severity"]
        counts[severity] = counts.get(severity, 0) + 1
    counts["total"] = len(findings)
    result = {
        "output_dir": output_dir,
        "findings": findings,
        "counts": counts,
        "ok": not findings,
        "codes": sorted({finding["code"] for finding in findings}),
        "facts": {
            "task_type": facts.get("task_type"),
            "code_files": facts.get("code_files"),
            "weighted_families": (facts.get("class_weight") or {}).get(
                "weighted_families"
            ),
            "unweighted_families": (facts.get("class_weight") or {}).get(
                "unweighted_families"
            ),
            "resampling": (facts.get("class_weight") or {}).get("resampling"),
            "subgroup_cells": (facts.get("subgroup") or {}).get("n_cells"),
            "shap": {
                key: (facts.get("shap") or {}).get(key)
                for key in (
                    "uses_safe_helper",
                    "helper_has_3d_handling",
                    "failures",
                )
            },
            "sample_accounting": facts.get("sample_accounting"),
            "spec_soundness": facts.get("spec_soundness"),
        },
    }
    # Phase 1j batch 41: a recompute of a released run's facts reads its
    # folder and must not write into it (``write=False``). The project's suite
    # rewrote methods_checks.json in 17 recorded run folders on every run,
    # with the same bytes, so no hash check could see it.
    if not write:
        return result
    try:
        path = os.path.join(output_dir, "methods_checks.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    except OSError:
        pass
    return result
