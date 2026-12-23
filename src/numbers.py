r"""Every reported number is keyed by its results path, and typed.

Issue 2: the Writer typed numbers out of a JSON dump, so nothing checked them.
The first fix generated one hashed macro per leaf
(\numResultsMeasurementResultsPCttItemhgdkem) and told the Writer to use the
macros. That stopped INVENTED numbers and created a worse failure: the macros
carry no meaning, so a model picked the one whose name looked closest and
bound a CTT item's n to the word "Female", and CTT statistics to the label
"Delta R-squared". LSAR called it FATAL, correctly.

This module now emits ONE command, \val{<key>}, where <key> is the artifact
path itself (\val{results.measurement_results.P1_ctt.items.0.item_total_r_n}).
The path is the meaning: a reader of the prompt cannot mistake an item-total
correlation for a group size, and a check can decide whether a sentence's
wording contradicts the key it cites.

Each key also carries a semantic type, which decides the formatting (APA:
counts are integers with separators, bounded quantities have no leading zero)
and lets VERIFYING check a binding without reading prose semantics.

An unknown key is a LaTeX error, not a blank: \val is defined with an
\ifcsname guard that calls \errmessage, so the compile-and-repair loop in
src/latex_repair.py sees it and the run fails closed (latex_errors_after_repair).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from src.results_view import is_long_numeric_array, is_superseded_key

#: Never emit more than this many keys. A results.json can carry thousands of
#: leaves; a manuscript cites tens. The cap keeps numbers.tex and the prompt
#: table reviewable, and it is applied after a stable sort so two runs over the
#: same artifact produce the same set.
#: Raised from 240 to 600 in Phase 1b: the Writer was given a truncated
#: inventory and invented the keys the table did not show ("results.icc.icc"),
#: which the compile then rejected. An inventory the model cannot see the end
#: of is an inventory it guesses at.
MAX_MACROS = 600

#: Characters allowed in a key. Anything else is replaced so that a key can sit
#: inside \csname and in a LaTeX argument without escaping.
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")

#: \val{...} uses in a manuscript.
_VAL_USE = re.compile(r"\\val\s*\{([^{}]*)\}")

# -- semantic types ---------------------------------------------------------
COUNT = "count"
P_VALUE = "p"
BOUNDED = "bounded"      # r, R2, delta-R2, CFI, TLI, RMSEA, SRMR, loadings
GENERAL = "general"      # estimates, SE, means, SD, z, chi-square
FIT = "fit"              # CFI/TLI/RMSEA/SRMR convention: three decimals
PERCENT = "percent"      # a 0-100 percentage key: prints with the unit ("18.28\%")
SIM_METRIC = "sim_metric"  # ADEMP Monte Carlo metrics (coverage, RMSE, bias, SE): three decimals with leading zero
SIM_MCSE = "sim_mcse"      # Monte Carlo standard errors: four decimals with leading zero

#: A true minus sign. An ASCII "-" before a digit is a hyphen to a reader; APA
#: wants U+2212. \ensuremath{-} is valid in running text and inside a macro
#: body, and pdflatex renders it as U+2212. tests/test_phase1d_numbers.py
#: compiles a document, extracts the PDF text and asserts the codepoint, so
#: this is a measured fact rather than a claim about the font.
MINUS = r"\ensuremath{-}"

#: Leaf-name patterns. Order matters: the first match wins.
#:
#: Phase 1d §2.2: the type comes from the key's own name, never from the
#: surrounding path. The Phase 1c version fell back to a regex over the WHOLE
#: key, so a parent's type leaked into its children: results.icc.msb matched
#: the "icc" rule and the unbounded mean square printed as ".08". Unbounded
#: statistics are matched explicitly FIRST after the p/count/fit rules, so
#: that no inheritance can give them a leading zero removed.
_TYPE_RULES: tuple[tuple[str, str], ...] = (
    (r"(^|[._])(p|p_value|pvalue|p_val)([._]|$)", P_VALUE),
    (
        r"(^|[._])(n|n_[a-z0-9]+|count|counts|[a-z0-9_]*count[a-z0-9_]*|"
        r"n_rows|n_cols|df|k|nobs|"
        r"confidence_level|ci_level|tp|tn|fp|fn|true_positive[s]?|"
        r"false_positive[s]?|true_negative[s]?|false_negative[s]?|"
        r"support|overlap|group_overlap|n_overlap|overlap_count|"
        # Tuning choices are integers, not decimals: a random forest's
        # max_depth is 5, never "5.00" (p1j numbers.tex printed 5.00/10.00).
        r"max_depth|max_leaf_nodes|min_samples_leaf|min_samples_split|"
        r"num_leaves|epochs|iterations|positive_label|class_label|labels|"
        # Phase 1e §2.6: integer-valued counts by artifact path -- rows,
        # depth, folds and the median cluster size (owner G5: "2626.00
        # training rows", "a depth-2.00 decision tree", "a median of 10.00
        # students per cluster").  rows covers train_rows/test_rows/
        # rows_dropped; folds covers n_folds/cross_fitting_folds.
        r"[a-z0-9_]*rows?|cross_fitting_folds|n_folds|[a-z0-9_]*folds?|"
        r"[a-z0-9_]*depth[a-z0-9_]*|median_cluster_size|cluster_size_median|"
        r"total_non_converged|n_non_converged|non_converged|m_imputations|n_imputations|"
        r"n_scenarios|n_arms|n_factors|replications_executed|target_replications)"
        r"([._]|$)",
        COUNT,
    ),
    (
        # Hyperparameters are not bounded statistics: "clf__alpha" is the L1
        # penalty weight (0.001), not a reliability alpha, and an alpha or a
        # learning rate can exceed 1. Typing it GENERAL keeps the leading zero;
        # the adaptive-decimal rule in _format stops 0.001 from collapsing to
        # .00 (p1j numbers.tex printed exactly that).
        r"(^|[._])(clf__[a-z0-9_]+|learning_rate|l1_ratio|l2_ratio|"
        r"reg_alpha|reg_lambda|subsample|colsample[a-z_]*|min_child_weight)"
        r"([._]|$)",
        GENERAL,
    ),
    (
        r"(^|[._])class_balance([._]|$)",
        BOUNDED,
    ),
    (r"(^|[._])(cfi|tli|rmsea|srmr|gfi|agfi)([._]|$)", FIT),
    (
        # Phase 1i section 4.1 I15 (K4): a key whose own name says percentage is
        # a 0-100 quantity, not a proportion bounded by 1. The unit comes from
        # the key, so the macro body carries the percent sign and no [bounded]
        # class is applied.  Matched before the bounded/difference rule so
        # "pct_missing", "metric_change_pct" and "percent_*" cannot become
        # proportions.
        r"(^|[._])(pct|pct_[a-z0-9_]+|[a-z0-9_]*_pct|percent|percent_[a-z0-9_]+|"
        r"percentage|[a-z0-9_]*_percent)([._]|$)",
        PERCENT,
    ),
    (
        r"(^|[._])(r|r2|delta_r2|delta_cfi|delta_rmsea|corr|correlation|prop|"
        r"proportion|share|propensity|"
        r"standardized_loading|loading|loadings|lambda|auc|auroc|"
        r"roc_auc|auc_ci_lower|auc_ci_upper|auc_diff|delta_auc|f1|f2|"
        r"accuracy|balanced_accuracy|"
        r"precision|recall|sensitivity|specificity|ppv|npv|ece|brier|alpha|"
        r"brier_score|icc|kappa|"
        r"omega|reliability|cramers_v|phi|prevalence|metric_value|floor)([._]|$)",
        BOUNDED,
    ),
    (
        # Unbounded statistics MUST keep a leading zero (0.08, not .08): a
        # mean square, a variance, a slope, an intercept and a test statistic
        # are not proportions. Listed explicitly so the absence of a bounded
        # rule is a decision, not an accident, and so that no parent-path
        # inheritance can reach them.
        r"(^|[._])(msb|msw|mean_square|mean_squares|variance|variances|var|"
        r"sd|std|standard_error|se|slope|intercept|z|z_stat|z_score|t|t_stat|"
        r"t_value|f|f_stat|f_value|f_test|chi2|chi_square|chisq|chi_squared|"
        r"lr_stat|lrt_stat|likelihood_ratio|statistic|beta|coef|coefficient|"
        r"estimate|rmse|mae|mse|mean)([._]|$)",
        GENERAL,
    ),
)

#: Decimals per type. APA: two for most statistics, three for fit indices and
#: p-values, none for counts; ADEMP simulation tables require 3-4 decimals.
_DECIMALS = {COUNT: 0, P_VALUE: 3, FIT: 3, BOUNDED: 2, GENERAL: 2, PERCENT: 2, SIM_METRIC: 3, SIM_MCSE: 4}

#: Suffixes that mark an interval bound. The bound inherits the estimate's
#: type: auc_ci_lower -> auc (bounded), delta_ci_upper -> delta (whatever the
#: difference is). Longest first, so ci_clustered is not read as ci.
_BOUND_SUFFIXES: tuple[str, ...] = (
    "conf_int_lower",
    "conf_int_upper",
    "bootstrap_ci",
    "lower_bound",
    "upper_bound",
    "ci_standard",
    "ci_clustered",
    "ci_lower",
    "ci_upper",
    "ci_low",
    "ci_high",
    "interval",
    "lower",
    "upper",
    "ci",
    "ll",
    "ul",
    "lo",
    "hi",
    "min",
    "max",
)

#: Leaf labels that name a position inside a parent quantity (the three
#: achievement tertiles, the low/high ends of a range). A value at a position
#: has the parent's type: tertile_incremental_auc.low is an AUC increment.
_POSITION_LABELS = frozenset(
    {"low", "mid", "middle", "high", "top", "bottom", "median", "min", "max"}
)

#: Suffixes that name a DERIVED quantity: a difference or a change inherits
#: the estimate's type (an AUC difference is bounded). The estimate itself is
#: named by a sibling or ancestor key, so inventory() resolves those.
_DERIVED_SUFFIXES: tuple[str, ...] = (
    "_difference",
    "_diff",
    "_delta",
    "_change",
    "_gain",
    "_gap",
    "_spread",
    "_range",
)

#: Tokens that, in a sibling or ancestor key name, name a bounded metric.
#: Used only to resolve the type of an interval bound or derived quantity that
#: cannot name its estimate itself (results.best_model_ci_standard.0 is an
#: interval on the best model's AUC; results.model_comparison_test.ci_lower is
#: the AUC-difference interval). Never used to type a plain scalar leaf.
_BOUNDED_TOKENS = frozenset(
    {
        "auc",
        "auroc",
        "r2",
        "icc",
        "brier",
        "ece",
        "kappa",
        "alpha",
        "omega",
        "rmsea",
        "cfi",
        "tli",
        "srmr",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "f2",
        "corr",
        "correlation",
        "prop",
        "proportion",
        "share",
        "pct",
        "percent",
        "percentage",
        "propensity",
        "loading",
        "loadings",
        "reliability",
        "prevalence",
        "phi",
        "lambda",
        "cramers",
    }
)

#: Tokens that name an unbounded statistic, for the same resolution.
_UNBOUNDED_TOKENS = frozenset(
    {
        "msb",
        "msw",
        "variance",
        "var",
        "sd",
        "std",
        "se",
        "slope",
        "intercept",
        "beta",
        "coef",
        "coefficient",
        "z",
        "t",
        "f",
        "chi2",
        "chisq",
        "rmse",
        "mae",
        "mse",
        "mean",
        "statistic",
        "stat",
        "estimate",
    }
)


def _segments(key: str) -> list[str]:
    return [segment for segment in str(key or "").split(".") if segment]


def _match_rules(name: str) -> Optional[str]:
    """The semantic type a leaf name declares, if any."""
    for pattern, kind in _TYPE_RULES:
        if re.search(pattern, name):
            return kind
    return None


def _strip_value_position(leaf: str) -> tuple[str, bool]:
    """(name, is_value_at_a_position) for a leaf.

    * a list index ("0", "ci.0") names a position inside its parent;
    * a bound suffix ("auc_ci_lower") is stripped to the estimate it bounds;
    * a position label ("low", "high") names one end of its parent quantity.

    The flag says the leaf does NOT carry its own type: it inherits.
    """
    name = leaf
    position = False

    indexed = re.match(r"^(.*?)[._](\d+)$", name)
    if indexed:
        name = indexed.group(1)
        position = True
    elif name.isdigit():
        return "", True

    if name in _POSITION_LABELS:
        return "", True

    for suffix in _BOUND_SUFFIXES:
        for separator in ("_", "."):
            tail = separator + suffix
            if name.endswith(tail):
                name = name[: -len(tail)]
                position = True
                break
        if position:
            break
    return name, position


def _is_derived(name: str) -> bool:
    """True when the leaf names a difference/change, not an estimate."""
    if name in {"diff", "difference", "delta", "change", "gain", "gap", "spread", "range"}:
        return True
    return name.endswith(_DERIVED_SUFFIXES)


def _classify_segments(segments: list[str]) -> tuple[Optional[str], bool]:
    """(declared type, may_inherit) for a key's path segments.

    Phase 1e §2.6: a value at a list position (category_counts.S1MTESTS.1)
    inherits the type of the NEAREST ancestor whose name declares one, not
    only its immediate parent.  The immediate parent there is the item label
    (S1MTESTS), so the parent-only lookup left 682.00 typed general.
    """
    if not segments:
        return None, False
    leaf = segments[-1].lower()
    name, position = _strip_value_position(leaf)
    if name:
        kind = _match_rules(name)
        if kind:
            return kind, False
        if _is_derived(name):
            return None, True
    if position and len(segments) >= 2:
        for ancestor in reversed(segments[:-1]):
            ancestor_name, _ = _strip_value_position(ancestor.lower())
            if not ancestor_name:
                continue
            kind = _match_rules(ancestor_name)
            if kind:
                return kind, False
    if not position and not name:
        return None, False
    # Phase 1e §2.6: a value whose own label says nothing still inherits a
    # COUNT from a count-naming ancestor ("grouping_level_counts.X1SEX.Male"
    # holds the group size).  Only counts inherit this way: a bounded or
    # unbounded ancestor names a diagnostic curve or container, not the
    # leaf's statistical type.
    if not position:
        for ancestor in reversed(segments[:-1]):
            ancestor_name, _ = _strip_value_position(ancestor.lower())
            if ancestor_name and _match_rules(ancestor_name) == COUNT:
                return COUNT, False
    return None, position or bool(name and _is_derived(name))


def _container_of(root: dict[str, Any], relative: list[str]) -> Any:
    """The dict/list that holds the leaf, walking the artifact tree."""
    node: Any = root
    chain: list[Any] = [root]
    for segment in relative:
        if isinstance(node, dict) and segment in node:
            node = node[segment]
            chain.append(node)
        elif isinstance(node, list) and segment.isdigit() and int(segment) < len(node):
            node = node[int(segment)]
            chain.append(node)
        else:
            return chain[-1]
    if isinstance(node, list) and len(chain) >= 2:
        # The leaf is an index into this list; its estimate is named beside
        # the list, not inside it (results.best_model_ci_standard.0).
        return chain[-2]
    return chain[-1]


def _metric_kind_from_names(names: Any) -> Optional[str]:
    """A type implied by metric words in sibling/ancestor key names."""
    tokens: set[str] = set()
    for name in names:
        tokens.update(
            token for token in re.split(r"[^a-z0-9]+", str(name).lower()) if token
        )
    if tokens & _BOUNDED_TOKENS:
        return BOUNDED
    if tokens & _UNBOUNDED_TOKENS:
        return GENERAL
    return None


def _inherit_kind(
    segments: list[str],
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]],
) -> Optional[str]:
    """Resolve an interval bound or derived quantity's type from its artifact."""
    if not segments:
        return None
    root_name = segments[0].lower()
    if root_name == "results":
        root = results
    elif root_name == "data_report":
        root = data_report
    else:
        return None
    if not isinstance(root, dict):
        return None
    container = _container_of(root, segments[1:-1])
    if isinstance(container, dict):
        primary = container.get("primary_metric")
        if isinstance(primary, str):
            kind = _match_rules(primary.lower())
            if kind:
                return kind
        sibling = _metric_kind_from_names(container.keys())
        if sibling:
            return sibling
    return _metric_kind_from_names(segments[1:-1])


def classify(key: str) -> str:
    """The semantic type of a key, from its own name and value position."""
    kind, _ = _classify_segments(_segments(key))
    return kind or GENERAL


#: Phase 1e §2.6: "groups.*" is a count-like path (the owner's list names
#: n_*, *count*, groups.*, *rows*, depth, folds and median cluster size).  The
#: value decides: a group block also holds means and CIs, so a float that is
#: not integer-valued keeps its statistical type; an integer-valued float in a
#: group block is a count and must render like one.
_GROUP_PATH_RE = re.compile(r"(^|[._])[a-z0-9_]*groups?([._]|$)", re.IGNORECASE)


def _resolve_artifact_value(
    key: str,
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]],
) -> Optional[float]:
    """The numeric value at a key's artifact path, or None."""
    segments = _segments(key)
    if not segments:
        return None
    root_name = segments[0].lower()
    if root_name == "results":
        node: Any = results
    elif root_name == "data_report":
        node = data_report
    else:
        return None
    for segment in segments[1:]:
        if isinstance(node, dict) and segment in node:
            node = node[segment]
        elif isinstance(node, list) and segment.isdigit() and int(segment) < len(node):
            node = node[int(segment)]
        else:
            return None
    if isinstance(node, bool) or not isinstance(node, (int, float)):
        return None
    value = float(node)
    if not math.isfinite(value):
        return None
    return value


#: Phase 1f section 6 / Q33 (owner-approved value-aware integer rendering):
#: a value renders as an integer with thousands separators when it is a JSON
#: integer, or when it is a float equal to an integer and its key is not a
#: fixed-precision statistic. The statistic vocabulary below is what keeps a
#: genuine 0.00 (a difference, a fit index) from being printed as a count.
_FIXED_PRECISION_TOKEN_RE = re.compile(
    r"(?i)(^|[._])(cfi|tli|rmsea|srmr|chisq|chi2|chi_square|p|pvalue|p_value|"
    r"alpha|omega|auc|auroc|pr_auc|brier|corr|correlation|rho|loading|loadings|"
    r"est|est_std|se|std_err|standard_error|beta|coef|coefficient|slope|"
    r"intercept|r2|r_squared|pseudo_r2|delta|diff|difference|change|gain|"
    r"increase|decrease|effect|estimate|mean|sd|median|prop|proportion|rate|"
    r"share|prob|probability|score|index|icc|rmse|mae|loglik|log_lik|aic|bic|"
    r"variance|sd_|bf|e_value|evalue|pct|percent|percentage)([._]|$)"
)

#: Leaves the owner named as counts even when a generic classifier wouldn't:
#: degrees of freedom, seeds and the n-family are counts.
_COUNT_LEAVES = frozenset(
    {
        "df", "n", "n_obs", "n_cases", "n_test", "n_train", "n_analytic",
        "n_total", "n_clusters", "n_items", "n_categories", "n_parameters",
        "n_free", "n_missing", "n_flagged", "n_folds", "n_reps", "n_boot",
        "n_bootstrap", "n_sim", "n_groups", "n_strata", "count", "k",
        "folds", "depth", "seed", "random_state", "iterations", "n_iter",
    }
)


def _is_fixed_precision_key(key: str) -> bool:
    return bool(_FIXED_PRECISION_TOKEN_RE.search(str(key or "")))


#: Leaves of the n-family: a sample size stays a count whatever its value. A
#: weighted or an effective n (1523.7) is cited as "n = ...", and a check
#: reads a general number bound that way as a statistic taken for a count.
_N_FAMILY_LEAF_RE = re.compile(r"^(?:n|nobs|n_[a-z0-9_]+)$")
#: What a general number looks like when it prints as a whole number: digits,
#: an optional point and zeros only ("5.00", "0.00", "17335.00").
_PRINTS_AS_WHOLE_RE = re.compile(r"^\D*\d+(?:\.0+)?$")


def _has_fraction(value: Any) -> bool:
    """True for a finite float that is not a whole number."""
    if isinstance(value, bool) or not isinstance(value, float):
        return False
    try:
        return math.isfinite(value) and not float(value).is_integer()
    except (OverflowError, ValueError):
        return False


def _fraction_overrules_count(key: str, value: Any) -> bool:
    """Whether a key typed as a count by its name is printed as a general number.

    All three must hold: the recorded value is a finite float with a
    fractional part; the key's leaf is not of the n-family; and the general
    rendering of the value shows that fraction. A value that would print as a
    whole number with zeros behind it (5.004 as "5.00", 0.000004 as "0.00",
    float noise around 17335) stays a count: "5.00" says no more than "5", and
    the number audit reads it as a count printed with decimals.
    """
    if not _has_fraction(value):
        return False
    leaf = str(key or "").rsplit(".", 1)[-1].lower()
    if _N_FAMILY_LEAF_RE.match(leaf):
        return False
    try:
        rendered = _format(float(value), GENERAL)
    except (ValueError, OverflowError):
        return False
    return not _PRINTS_AS_WHOLE_RE.match(rendered.replace(MINUS, ""))


def _value_aware_kind_from_value(key: str, kind: str, value: Any) -> str:
    """Q33: integer-valued quantities render as integer counts.

    A JSON integer is a count whatever its name. A float equal to an integer is
    a count unless its key is a fixed-precision statistic (a difference of 0.00
    is still 0.00) -- and degrees of freedom / seeds are always counts.

    Takes the value the walker already found: a raw path can contain a dotted
    dict key (participant_flow["keys"]["participant_flow.evaluated..."]) and
    re-splitting it on dots would resolve the wrong node.
    """
    if kind in (P_VALUE, PERCENT, SIM_METRIC, SIM_MCSE):
        return kind
    if kind == COUNT:
        # The fix trial (2026-11-14, after run 12): a count is a whole number.
        # A key typed as a count by its name whose recorded value has a
        # fractional part is not one, and printing it as a count hides the
        # value: dev round 101's causal-forest average, ate_on_overlap =
        # 0.114 (the name ends in "overlap", a count word), was shown to the
        # Writer and printed in the paper as "0"; the interval bounds of a
        # table's rows (-0.18, typed by the word "rows" above them) print as
        # "0" too. Such a key is typed GENERAL, and nothing else changes: a
        # whole-number value under a count name stays a count, and so do a
        # sample size and a value that would print as a whole number with
        # zeros behind it (_fraction_overrules_count).
        return GENERAL if _fraction_overrules_count(key, value) else kind
    if value is None:
        return kind
    # Phase 1i section 4.1 I15: [bounded] is only for quantities that cannot
    # exceed 1. A key whose recorded value is outside [-1, 1] is not bounded --
    # the class (or the artifact) is wrong, and printing it with a stripped
    # leading zero would hide that.  Demote to GENERAL and record the mismatch
    # for the release record (unit_mismatch_findings).
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = None
    if kind == BOUNDED and numeric is not None and abs(numeric) > 1.0:
        return GENERAL
    leaf = str(key or "").rsplit(".", 1)[-1].lower()
    is_integer_valued = False
    if isinstance(value, bool):
        return kind
    if isinstance(value, int):
        is_integer_valued = True
    elif isinstance(value, float):
        try:
            is_integer_valued = bool(math.isfinite(value)) and float(value).is_integer()
        except (OverflowError, ValueError):
            is_integer_valued = False
    if not is_integer_valued:
        return kind
    if leaf in _COUNT_LEAVES:
        return COUNT
    # The number of items per factor is an item count even though its ancestor
    # is the omega block (a fixed-precision name).
    if "items_per_factor" in str(key or "") or "n_items" in str(key or ""):
        return COUNT
    if _is_fixed_precision_key(key):
        return kind
    if kind in (GENERAL, FIT, BOUNDED):
        return COUNT
    return kind


def _value_aware_kind(
    key: str,
    kind: str,
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]],
) -> str:
    value = _resolve_artifact_value(key, results, data_report)
    return _value_aware_kind_from_value(key, kind, value)


def classify_with_context(
    key: str,
    results: Optional[dict[str, Any]] = None,
    data_report: Optional[dict[str, Any]] = None,
) -> str:
    """classify(), plus inheritance for interval bounds and differences.

    "Interval bounds and differences inherit the estimate's type" (§2.2) needs
    the artifact for keys that cannot name their estimate: the list-valued
    results.best_model_ci_standard.0 is bounded because the artifact says
    primary_metric is auc; results.model_comparison_test.ci_lower is bounded
    because its sibling auc_diff is.

    Phase 1e §2.6 adds one value-aware rule: an integer-valued float on a
    count-like path (n_*, *count*, groups.*, *rows*, depth, folds, median
    cluster size) is a count.  The leaf rules above already declare most of
    those names; this catches a label under a groups block ("groups.Female"
    holding 9,626), which no leaf name can type on its own.
    """
    segments = _segments(key)
    if len(segments) >= 2 and segments[-2] == "response_distribution":
        from src import registry_resolver

        ds_tag = str(
            (data_report.get("dataset") if isinstance(data_report, Mapping) else "")
            or (results.get("dataset") if isinstance(results, Mapping) else "")
            or ""
        ).strip()
        is_gen = registry_resolver.active() is not None or ds_tag.startswith("gen_")
        parent_node: Any = None
        if is_gen and segments[0].lower() == "results":
            parent_node = results
        elif is_gen and segments[0].lower() == "data_report":
            parent_node = data_report
        for seg in (segments[1:-1] if is_gen else ()):
            if isinstance(parent_node, Mapping) and seg in parent_node:
                parent_node = parent_node[seg]
            elif isinstance(parent_node, list) and seg.isdigit() and int(seg) < len(parent_node):
                parent_node = parent_node[int(seg)]
            else:
                parent_node = None
                break
        if isinstance(parent_node, Mapping):
            dist_vals = [
                float(v)
                for v in parent_node.values()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            ]
            if dist_vals and any(v > 1.0 for v in dist_vals) and sum(v for v in dist_vals if v >= 0.0) > 1.5:
                return PERCENT
    lowered_key = str(key or "").lower()
    if any(
        blk in lowered_key
        for blk in (
            "arm_metrics.",
            "sensitivity_and_fallback_metrics.",
            "protocol_contrasts.",
            "paired_contrasts.",
            "simulation_cells.",
            "extension_metrics.",
            "best_arm_contrasts.",
        )
    ):
        leaf_l = segments[-1].lower() if segments else ""
        if leaf_l in {"n_used", "n_valid", "n_obs", "replications_executed"} or leaf_l.endswith("_count"):
            return COUNT
        if leaf_l in {"p", "p_value", "pvalue", "p_val"}:
            return P_VALUE
        if leaf_l == "mcse" or leaf_l.endswith("_mcse"):
            return SIM_MCSE
        return SIM_METRIC
    if (
        "invariance_rule.thresholds." in lowered_key
        or re.search(r"p6_invariance(?:_numeric_sensitivity)?\.[^.]+\.rule\.thresholds\.", lowered_key)
    ) and segments and segments[-1].lower() in ("delta_rmsea", "rmsea_change"):
        return FIT
    kind, may_inherit = _classify_segments(segments)
    if not kind and may_inherit:
        kind = _inherit_kind(segments, results, data_report)
    if not kind and _GROUP_PATH_RE.search(key or ""):
        value = _resolve_artifact_value(key, results, data_report)
        if value is not None and value.is_integer():
            kind = COUNT
    return _value_aware_kind(key, kind or GENERAL, results, data_report)


def _format(value: float, kind: str) -> str:
    """APA-shaped LaTeX for one value.

    * a count is an integer with thousands separators (no overlap is "0");
    * a bounded quantity has no leading zero (.34); an unbounded statistic
      keeps it (0.34);
    * a negative value uses a true minus sign (U+2212 when typeset), never an
      ASCII hyphen;
    * a value that rounds to zero is written without a sign: 0.00 / .00.
    """
    if not math.isfinite(value):
        raise ValueError("not a finite number")

    if kind == COUNT:
        text = f"{int(round(value)):,}".replace(",", "{,}")
        return MINUS + text[1:] if text.startswith("-") else text

    if kind == PERCENT:
        # Phase 1i section 4.1 I15: the unit comes from the key. A percentage
        # prints as a percentage on the 0-100 scale, with the leading zero
        # (it is not a proportion bounded by 1), and a zero percentage is the
        # word "none" in a sentence.  Small percentages keep two significant
        # digits (0.0071813 -> 0.0072), because a 0.01 would fabricate the
        # number and hide a one-in-13,925 case.
        if value == 0.0:
            return "none"
        negative = value < 0
        magnitude = abs(value)
        decimals = _DECIMALS[PERCENT]
        if 0.0 < magnitude < 0.01:
            decimals = min(4, decimals + (2 if magnitude < 0.001 else 2))
        text = f"{magnitude:.{decimals}f}"
        if float(text) == 0.0:  # never print a fabricated zero
            for extra in range(decimals + 1, 6):
                candidate = f"{magnitude:.{extra}f}"
                if float(candidate) != 0.0:
                    text = candidate
                    break
        return (MINUS if negative else "") + text + r"\%"

    decimals = _DECIMALS.get(kind, 2)
    negative = value < 0
    text = f"{abs(value):.{decimals}f}"
    # A small non-zero value must not be printed as zero: 0.001 rounded to two
    # decimals is 0.00, which is a fabricated number, and "-0.00" is never
    # printed either. Show another decimal instead (up to four). p-values are
    # the exception -- p < .001 is the APA convention, not a truncation.
    if kind != P_VALUE and value != 0.0 and float(text) == 0.0:
        from src import registry_resolver

        gen_active = registry_resolver.active() is not None
        max_extra = 7 if gen_active else 5
        for extra_decimals in range(decimals + 1, max_extra):
            candidate = f"{abs(value):.{extra_decimals}f}"
            if float(candidate) != 0.0:
                text = candidate
                break
        else:
            if gen_active and decimals < 4:
                text = f"{abs(value):.4f}"
    if negative and float(text) != 0.0:
        # 0.0045 rounds to 0.00, and "-0.00" is never printed (§2.2).
        if kind in (BOUNDED, P_VALUE, FIT) and text.startswith("0."):
            return MINUS + text[1:]
        return MINUS + text
    if kind in (BOUNDED, P_VALUE, FIT) and text.startswith("0."):
        return text[1:]
    return text


@dataclass(frozen=True)
class NumberEntry:
    """One reported quantity, its key, its type, and where it came from."""

    key: str
    macro: str          # kept for the old call sites; == key
    value: float
    rendered: str
    source: str
    label: str
    kind: str = GENERAL
    validated: Optional[bool] = None
    caveat: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "rendered": self.rendered,
            "source": self.source,
            "label": self.label,
            "type": self.kind,
            "validated": self.validated,
            "caveat": self.caveat,
        }


def _safe_key(path: str) -> str:
    return _UNSAFE.sub("-", path).strip("-")


def _walk(
    node: Any,
    path: tuple[str, ...],
    out: list[tuple[tuple[str, ...], float]],
    *,
    depth: int = 0,
    skip_raw_arrays: bool = True,
) -> None:
    if depth > 8:
        return
    if isinstance(node, dict):
        for key in sorted(node):
            # Phase 1j WP4: a superseded Analyst record (estimates_analyst,
            # sensitivity.e_value_analyst, positivity_diagnostics_analyst) is
            # kept for audit, never cited. No recorded numbers.tex listed one.
            if is_superseded_key(key):
                continue
            _walk(node[key], path + (str(key),), out, depth=depth + 1, skip_raw_arrays=skip_raw_arrays)
    elif isinstance(node, list):
        # Phase 1j WP1: a per-unit or per-threshold array (propensity scores,
        # test predictions, ROC/PR curve points) is recorded for the figures,
        # never cited. Its entries used to fill the capped list in key order:
        # in ho_cau r1 propensity scores took 327 of the 600 slots and pushed
        # the E-value and the Table 1 numbers out, so they could not be cited.
        if skip_raw_arrays and is_long_numeric_array(node):
            return
        for index, item in enumerate(node):
            _walk(item, path + (str(index),), out, depth=depth + 1, skip_raw_arrays=skip_raw_arrays)
    elif isinstance(node, bool):
        return
    elif isinstance(node, (int, float)):
        value = float(node)
        if value != value or value in (float("inf"), float("-inf")):
            return
        out.append((path, value))


def _meaning(path: tuple[str, ...]) -> str:
    """A human reading of the path, for the prompt table.

    Not a semantic mapping - the path IS the meaning - but underscores and
    camelCase become words so the table can be read rather than decoded.
    """
    parts = []
    for segment in path:
        words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", segment).replace("_", " ")
        parts.append(words.strip())
    return " / ".join(p for p in parts if p)


def primary_result_keys(spec: Any) -> list[str]:
    """The primary-analysis result keys a locked spec declares.

    Phase 1f section 6 / H13: those keys must survive the macro cap. When they
    were cut, numbers.tex had no primary estimate, so the abstract fallback
    could not be built and the Writer could not cite the estimate it was asked
    to lead with.
    """
    if not isinstance(spec, dict):
        return []
    declaration = spec.get("primary_analysis")
    if not isinstance(declaration, dict):
        return []
    declared = declaration.get("result_keys") or []
    if isinstance(declared, str):
        declared = [declared]
    keys: list[str] = []
    for key in declared:
        text = str(key).strip()
        if not text:
            continue
        if text.startswith("results."):
            text = text[len("results."):]
        if text not in keys:
            keys.append(text)
    return keys


def _required_match(raw_key: str, required: list[str]) -> bool:
    """Loose match: a result_key may name a leaf or a whole subtree."""
    for candidate in required:
        if not candidate:
            continue
        if raw_key == candidate or raw_key == "results." + candidate:
            return True
        if raw_key.startswith(candidate + ".") or raw_key.startswith(
            "results." + candidate + "."
        ):
            return True
        if raw_key.endswith("." + "results." + candidate):
            return True
    return False


def _writer_label(
    raw_key: str,
    path: tuple[str, ...],
    results: Any,
    *,
    precomputed_leaves: Optional[dict[str, str]] = None,
    precomputed_registry: Optional[dict[str, str]] = None,
) -> str:
    """The Writer-facing meaning, with the registry label for identifier leaves.

    Phase 1f section 5.6: the key table the Writer reads must carry the label
    (p_overall -> overall p-value), not only a mechanical meaning, or the model
    has no written-out form to use and copies the raw key.

    Phase 1j batch 47: the threshold and criterion-value leaves of the two
    threshold blocks (results.decision_threshold, results.probability_
    calibration.threshold) are labelled here, keyed on the full path and the
    block's criterion (src.decision_thresholds.threshold_label): a criterion
    block's value is "Youden index J (a statistic, not a cutoff)" (round 110's
    paper printed it as "a fixed 0.45 cutoff"), and each threshold says what
    it applies to. Never a leaf label in src.name_labels, whose map also feeds
    the prose identifier repair.
    """
    meaning = _meaning(path)
    try:
        from src.decision_thresholds import threshold_label

        named = threshold_label(raw_key, results)
    except Exception:  # noqa: BLE001 - labels are advisory for the table
        named = None
    if named:
        return meaning + " [" + named + "]"
    try:
        from src.name_labels import key_label

        label = str(
            key_label(
                raw_key,
                results=results,
                _precomputed_leaves=precomputed_leaves,
                _precomputed_registry=precomputed_registry,
            )
            or ""
        ).strip()
    except Exception:  # noqa: BLE001 - labels are advisory for the table
        return meaning
    if not label or label == raw_key or label.lower() == meaning.lower():
        return meaning
    return meaning + " [" + label + "]"


def inventory(
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]] = None,
    *,
    max_macros: int = MAX_MACROS,
    required_keys: Optional[list[str]] = None,
    skip_raw_arrays: bool = True,
) -> list[NumberEntry]:
    """The numbers this run can honestly report, keyed by their artifact path.

    'required_keys' are kept even when the macro cap would have cut them: the
    primary-analysis keys are what the abstract and the headline sentence cite,
    so a cap that drops them turns a complete analysis into an uncitable one.

    Per-unit arrays (src/results_view.is_long_numeric_array) are not listed;
    skip_raw_arrays=False reproduces the pre-1j list for measurement.
    """
    leaves: list[tuple[tuple[str, ...], float]] = []
    _walk(results or {}, ("results",), leaves, skip_raw_arrays=skip_raw_arrays)
    _walk(data_report or {}, ("data_report",), leaves, skip_raw_arrays=skip_raw_arrays)

    entries: list[NumberEntry] = []
    seen: set[str] = set()
    try:
        from src.name_labels import _result_leaf_labels, load_registry_labels

        pre_leaves: Optional[dict[str, str]] = _result_leaf_labels(results)
        pre_reg: Optional[dict[str, str]] = load_registry_labels(None)
    except Exception:  # noqa: BLE001
        pre_leaves = None
        pre_reg = None
    for path, value in leaves:
        raw_key = ".".join(path)
        key = _safe_key(raw_key)
        if key in seen:
            continue
        seen.add(key)
        # Classify with the RAW path: a label such as
        # "groups.Fifth (highest) quintile" is sanitised for the macro name, and
        # the sanitised path can no longer be resolved in the artifact, which
        # left integer group counts typed general and printed "5021.00".
        kind = _value_aware_kind_from_value(
            raw_key, classify_with_context(raw_key, results, data_report), value
        )
        validated: Optional[bool] = None
        caveat = ""
        if key.startswith("results.icc"):
            icc_block = (results or {}).get("icc") if isinstance(results, dict) else {}
            if isinstance(icc_block, dict):
                if icc_block.get("validated") is False:
                    validated = False
                    caveat = (
                        "UNVALIDATED: reconstructed pseudo-school clusters; "
                        "the sentence must say so"
                    )
                elif icc_block.get("validated") is True:
                    validated = True
                    source = str(icc_block.get("cluster_source") or "").strip()
                    if source:
                        caveat = f"computed on {source}"
        entries.append(
            NumberEntry(
                key=key,
                macro=key,
                value=value,
                rendered=_format(value, kind),
                source=".".join(path),
                label=_writer_label(
                    raw_key,
                    path,
                    results,
                    precomputed_leaves=pre_leaves,
                    precomputed_registry=pre_reg,
                ),
                kind=kind,
                validated=validated,
                caveat=caveat,
            )
        )
    required = [str(key) for key in (required_keys or []) if str(key or "").strip()]
    if required:
        kept: list[NumberEntry] = []
        rest: list[NumberEntry] = []
        for entry in entries:
            if _required_match(entry.source, required) or _required_match(entry.key, required):
                kept.append(entry)
            else:
                rest.append(entry)
        kept.sort(key=lambda e: e.key)
        # The required keys always fit, even when they alone exceed the cap.
        budget = max(int(max_macros) - len(kept), 0)
        return kept + _within_cap(rest, budget)
    return _within_cap(entries, int(max_macros))


def _list_sizes(entries: list[NumberEntry]) -> dict[str, int]:
    """For each list (a key's path up to its first numeric segment), how many
    keys of this inventory sit in it."""
    sizes: dict[str, int] = {}
    for entry in entries:
        owner = _list_owner(entry.key)
        if owner:
            sizes[owner] = sizes.get(owner, 0) + 1
    return sizes


def _list_owner(key: str) -> str:
    segments = str(key).split(".")
    for index, segment in enumerate(segments):
        if segment.isdigit():
            return ".".join(segments[:index])
    return ""


def _within_cap(entries: list[NumberEntry], budget: int) -> list[NumberEntry]:
    """The keys that fit under the cap, in key order (Phase 1j batch 41).

    Below the cap every key is kept. Above it, the members of the largest
    lists go first: a key is kept by (the size of the list it sits in, 0 for
    a key in no list; then its name). The cap used to keep the first keys of
    the alphabet, so in a prediction run the per-bin calibration records
    (six lists of 50 in dev round 108's) pushed out everything after
    "results.probability_calibration": the subgroup results, the sensitivity
    analysis and the SHAP ranking, which the Writer still cited and the host
    then deleted.

    Phase 1j batch 47 (its second follow-up; class B, which keys the Writer
    is shown): the host's test flag rates (decision_threshold.test_flag_rate.*,
    probability_calibration.threshold.test_flag_rate) never push another key
    out. They rank last and enter only when room remains; every other key
    keeps its place in the order above. (Set on every path, they would have
    pushed out two keys a released paper cites:
    p1j_r2_paired_prediction_dropout_v1_r1's top calibration bin.)
    """
    if len(entries) <= budget:
        return sorted(entries, key=lambda e: e.key)
    sizes = _list_sizes(entries)
    ranked = sorted(
        entries,
        key=lambda e: (_ranks_last_at_cap(e.key), sizes.get(_list_owner(e.key), 0), e.key),
    )
    return sorted(ranked[: max(budget, 0)], key=lambda e: e.key)


def _ranks_last_at_cap(key: str) -> bool:
    """A key that enters numbers.tex only when every other key fits."""
    try:
        from src.decision_thresholds import is_flag_rate_key

        return is_flag_rate_key(key)
    except Exception:  # noqa: BLE001 - an unknown key keeps its place
        return False


def render_macros(entries: list[NumberEntry]) -> str:
    """numbers.tex: one \val command, one definition per key, no hashes.

    \val fails the compile on an unknown key. A blank would be indistinguishable
    from a quantity the analysis never produced, and a model that "fixes" the
    blank by typing a number is exactly the failure this file exists to stop.
    """
    lines = [
        "% Generated by src/numbers.py from this run's artifacts.",
        "% Do not edit. Key = artifact path. Unknown keys fail the compile.",
        r"\providecommand{\val}[1]{%",
        r"  \ifcsname num@#1\endcsname\csname num@#1\endcsname%",
        r"  \else\errmessage{Unknown number key: #1}\fi}",
        "",
    ]
    for entry in entries:
        lines.append(f"% {entry.source}  [{entry.kind}]  ({entry.label})")
        lines.append(
            r"\expandafter\newcommand\csname num@"
            + entry.key
            + r"\endcsname{"
            + entry.rendered
            + "}"
        )
    return "\n".join(lines) + "\n"


#: Phase 1i section 4.1 I15/I16: the production helpers that take the Writer's
#: recorded manuscript to the reader text.  They are pure string functions so
#: finalize/prose code can call them before the compile, and so the acceptance
#: tests can replay them on a recorded r2 cell's own paper.tex + rebuilt
#: numbers.tex.
_PERCENT_KEY_RE = re.compile(r"(?i)(^|[._])(pct|percent|percentage)([._]|$)")


def is_percent_key(key: str) -> bool:
    """True when the key's own name says its unit is percent (0-100 scale)."""
    return bool(_PERCENT_KEY_RE.search(str(key or "")))


def percent_keys(entries: list[NumberEntry]) -> set[str]:
    """The keys whose macro body already carries the percent unit."""
    return {entry.key for entry in entries if entry.kind == PERCENT or is_percent_key(entry.key)}


#: Words that make a percentage key a change, not a share, when one is a whole
#: part of the key's last segment (unit_mismatch_findings).
_PERCENT_CHANGE_WORDS = frozenset({"change", "diff", "delta", "gain", "drop", "increase", "decrease", "shift"})


def unit_mismatch_findings(entries: list[NumberEntry]) -> list[dict[str, Any]]:
    """Recorded values whose class contradicts the key's unit (section 1, I15).

    Observed-only, for the release record: a percentage key that is not on the
    0-100 scale, a proportion key above 1, or a [bounded] key outside [-1, 1]
    (the last is demoted at classification, so it is reported here from the
    value/name pair, not from the demoted class).
    """
    findings: list[dict[str, Any]] = []
    for entry in entries:
        value = float(entry.value)
        key = entry.key
        if is_percent_key(key):
            # Phase 1j batch 41: a percentage CHANGE may be negative or above
            # 100 by its nature. The cap's old alphabetical cut had kept such
            # keys out of every recorded list; with the new order
            # results.sensitivity_analysis.metric_change_pct (-3.58 in a
            # recorded prediction run) is in, and this observed-only check
            # read it as a unit mismatch (a false alarm, a narrowed check).
            # Whole parts of the last segment only (the second look:
            # "dropout_pct" and "item_difficulty_pct" are shares).
            if set(re.split(r"[_\-]+", key.rsplit(".", 1)[-1].lower())) & _PERCENT_CHANGE_WORDS:
                continue
            if value < 0.0 or value > 100.0:
                findings.append(
                    {
                        "code": "number_unit_mismatch",
                        "key": key,
                        "value": value,
                        "reason": "a percentage key records a value outside 0-100",
                    }
                )
            continue
        if entry.kind == BOUNDED or entry.kind == PERCENT:
            if entry.kind == BOUNDED and abs(value) > 1.0:
                findings.append(
                    {
                        "code": "number_unit_mismatch",
                        "key": key,
                        "value": value,
                        "reason": "a [bounded] key records a value it cannot reach",
                    }
                )
    return findings


def expand_val_macros(tex: str, entries: list[NumberEntry]) -> str:
    """Render a manuscript's \\val{key} uses with the given number inventory.

    Unknown keys are left untouched (the real compile turns them into a LaTeX
    error); this is the read-only rendering used by the acceptance tests and
    by any evidence report that must show the reader text.
    """
    values = {entry.key: entry.rendered for entry in entries}
    return _VAL_USE.sub(
        lambda match: values.get(match.group(1).strip(), match.group(0)), str(tex or "")
    )


_B71_SOFT_WS_STAR = r"(?:[ \t]|\n(?![ \t]*\n))*"
_B71_SOFT_WS_PLUS = r"(?:[ \t]|\n(?![ \t]*\n))+"
_P_SIGN = re.compile(r"(?P<lhs>[A-Za-z])\s*=\s*(?P<macro>\\val\{(?P<key>[^{}]+)\})")
_P_SIGN_GEN_MATH = re.compile(
    r"(?<![A-Za-z\\])(?P<lhs>[A-Za-z](?:_(?:\{(?:[^{}]|\{[^{}]*\})*\}|[A-Za-z0-9]))?)"
    + _B71_SOFT_WS_STAR
    + r"(?:(?P<amp1>&)" + _B71_SOFT_WS_STAR + r")?"
    + r"(?P<op>=|<|\\le(?:q)?|\\lt)"
    + _B71_SOFT_WS_STAR
    + r"(?:(?P<amp2>&)" + _B71_SOFT_WS_STAR + r")?"
    + r"(?P<macro>\\val\{(?P<key>[^{}]+)\})"
)
_P_SIGN_GEN_OUTSIDE = re.compile(
    r"(?:\$(?P<lhs_m>[pP](?:_(?:\{(?:[^{}]|\{[^{}]*\})*\}|[A-Za-z0-9]))?)\$"
    r"|(?P<em_box>\\ensuremath\{\s*(?P<lhs_em>[pP](?:_(?:\{(?:[^{}]|\{[^{}]*\})*\}|[A-Za-z0-9]))?)\s*\})"
    r"|(?<![A-Za-z0-9_\\$])(?P<lhs_b>[A-Za-z]))"
    + _B71_SOFT_WS_STAR
    + r"(?P<op>=|<|\\le(?:q)?|\\lt)"
    + _B71_SOFT_WS_STAR
    + r"(?P<macro>\\val\{(?P<key>[^{}]+)\})"
)
_P_SIGN_GEN_SPLIT_LEFT = re.compile(
    r"(?:\$\s*(?P<lhs_sm>[pP](?:_(?:\{(?:[^{}]|\{[^{}]*\})*\}|[A-Za-z0-9]))?)\s*(?:=|<|\\le(?:q)?|\\lt)\s*\$"
    r"|(?P<em_sm>\\ensuremath\{\s*(?P<lhs_sem>[pP](?:_(?:\{(?:[^{}]|\{[^{}]*\})*\}|[A-Za-z0-9]))?)\s*(?:=|<|\\le(?:q)?|\\lt)\s*\}))"
    + _B71_SOFT_WS_STAR
    + r"(?P<macro>\\val\{(?P<key>[^{}]+)\})"
)
_P_SIGN_GEN_SPLIT_RIGHT = re.compile(
    r"(?:\$\s*(?P<lhs_pm>[pP](?:_(?:\{(?:[^{}]|\{[^{}]*\})*\}|[A-Za-z0-9]))?)\s*\$"
    r"|(?<![A-Za-z0-9_\\$])(?P<lhs_pb>[pP]))"
    + _B71_SOFT_WS_STAR
    + r"(?:\$\s*(?:=|<|\\le(?:q)?|\\lt)"
    + _B71_SOFT_WS_STAR
    + r"(?P<macro_m>\\val\{(?P<key_m>[^{}]+)\})\s*\$"
    r"|(?P<em_rhs>\\ensuremath\{\s*(?:=|<|\\le(?:q)?|\\lt)"
    + _B71_SOFT_WS_STAR
    + r"(?P<macro_em>\\val\{(?P<key_em>[^{}]+)\})\s*\}))"
)
_P_PROSE_PREP_CORE = (
    r"(?:equal"
    + _B71_SOFT_WS_PLUS
    + r"to|at|below|under|(?:less|smaller)"
    + _B71_SOFT_WS_PLUS
    + r"than)"
)
_P_PROSE_VALUE_GEN = re.compile(
    r"(?P<pre>(?:\b(?:an?|the|its|their|all|both|these|those)"
    + _B71_SOFT_WS_PLUS
    + r")?(?:\b(?:overall|omnibus|two-sided|one-sided|adjusted|unadjusted|uniform|"
    r"non-?uniform|chi-square|exact|asymptotic|item-level)"
    + _B71_SOFT_WS_PLUS
    + r"){0,2}(?:\$p\$|\bp)(?:-|"
    + _B71_SOFT_WS_PLUS
    + r")(?P<val_n>values?))"
    + _B71_SOFT_WS_PLUS
    + r"(?:(?P<cop>is|was|are|were|equals?|equaled)(?:"
    + _B71_SOFT_WS_PLUS
    + r"(?P<cop_prep>"
    + _P_PROSE_PREP_CORE
    + r"))?"
    + _B71_SOFT_WS_PLUS
    + r"|(?P<prep>of|"
    + _P_PROSE_PREP_CORE
    + r")"
    + _B71_SOFT_WS_PLUS
    + r")(?P<macro>\\val\{(?P<key>[^{}]+)\})",
    re.IGNORECASE,
)
_P_PROSE_ITEM_AT_GEN = re.compile(
    r"(?P<pre>\b(?:item|indicator|statement|test|statistic|comparison|contrast)\b"
    r"(?:(?!\\val\{)(?:[^.;:,\n$%]|\n(?![ \t]*\n))){0,100}?)"
    + _B71_SOFT_WS_PLUS
    + r"(?:(?P<at_w>at)|(?P<vh>has|had|returned|yielded))"
    + _B71_SOFT_WS_PLUS
    + r"(?P<macro>\\val\{(?P<key>[^{}]+)\})"
)
_P_PROSE_PAREN_GEN = re.compile(
    r"\("
    + _B71_SOFT_WS_STAR
    + r"(?P<macro>\\val\{(?P<key>[^{}]+)\})"
    + _B71_SOFT_WS_STAR
    + r"\)"
)


def _b71_math_and_skip_masks(tex: str) -> tuple[bytearray, bytearray]:
    """(in_math, skip_mask) for active-registry small-p floor rewrites."""
    n = len(tex)
    in_math = bytearray(n)
    skip_mask = bytearray(n)
    tab_stack = 0
    math_env_stack = 0

    _math_tbox_re = re.compile(
        r"\\(?:text(?:rm|it|bf|sf|tt|up|normal|sc)?|mbox|hbox|emph)\*?\s*\{"
    )

    def _scan_textbox_in_math(box_start: int, open_end: int) -> int:
        if tab_stack:
            skip_mask[box_start:open_end] = b"\x01" * (open_end - box_start)
        k = open_end
        bdepth = 1
        while k < n and bdepth > 0:
            ck = tex[k]
            if ck == "%":
                cend = tex.find("\n", k)
                cend = n if cend == -1 else cend
                skip_mask[k:cend] = b"\x01" * (cend - k)
                k = cend
                continue
            if ck == "\\":
                m_em_in = re.match(r"\\ensuremath\s*\{", tex[k:])
                if m_em_in:
                    k = _scan_ensuremath(k, k + m_em_in.end())
                    continue
                if k + 1 < n and tex[k + 1] in "([":
                    d_in = "\\)" if tex[k + 1] == "(" else "\\]"
                    k = _scan_math_span(k, 2, d_in)
                    continue
                step = min(2, n - k)
                if tab_stack:
                    skip_mask[k : k + step] = b"\x01" * step
                k += step
                continue
            if ck == "$":
                d_in = "$$" if tex.startswith("$$", k) else "$"
                k = _scan_math_span(k, len(d_in), d_in)
                continue
            if ck == "{":
                bdepth += 1
                if tab_stack:
                    skip_mask[k] = 1
                k += 1
                continue
            if ck == "}":
                bdepth -= 1
                if tab_stack:
                    skip_mask[k] = 1
                if bdepth == 0:
                    return k + 1
                k += 1
                continue
            if tab_stack:
                skip_mask[k] = 1
            k += 1
        return k

    def _scan_math_span(start_idx: int, open_len: int, close_delim: str) -> int:
        if tab_stack:
            skip_mask[start_idx : start_idx + open_len] = b"\x01" * open_len
        else:
            in_math[start_idx : start_idx + open_len] = b"\x01" * open_len
        j = start_idx + open_len
        clen = len(close_delim)
        while j < n:
            c = tex[j]
            if c == "%":
                cend = tex.find("\n", j)
                cend = n if cend == -1 else cend
                skip_mask[j:cend] = b"\x01" * (cend - j)
                j = cend
                continue
            if tex.startswith(close_delim, j):
                end_p = j + clen
                if tab_stack:
                    skip_mask[j:end_p] = b"\x01" * clen
                else:
                    in_math[j:end_p] = b"\x01" * clen
                return end_p
            if c == "\\":
                m_tb = _math_tbox_re.match(tex[j:])
                if m_tb:
                    j = _scan_textbox_in_math(j, j + m_tb.end())
                    continue
                step = min(2, n - j)
                if tab_stack:
                    skip_mask[j : j + step] = b"\x01" * step
                else:
                    in_math[j : j + step] = b"\x01" * step
                j += step
                continue
            if tab_stack:
                skip_mask[j] = 1
            else:
                in_math[j] = 1
            j += 1
        return n

    def _scan_ensuremath(start_idx: int, open_end: int) -> int:
        skip_mask[start_idx:open_end] = b"\x01" * (open_end - start_idx)
        j = open_end
        depth = 1
        while j < n and depth > 0:
            c = tex[j]
            if c == "%":
                cend = tex.find("\n", j)
                cend = n if cend == -1 else cend
                skip_mask[j:cend] = b"\x01" * (cend - j)
                j = cend
                continue
            if c == "\\":
                m_tb = _math_tbox_re.match(tex[j:])
                if m_tb:
                    j = _scan_textbox_in_math(j, j + m_tb.end())
                    continue
                step = min(2, n - j)
                if tab_stack:
                    skip_mask[j : j + step] = b"\x01" * step
                else:
                    in_math[j : j + step] = b"\x01" * step
                j += step
                continue
            if c == "{":
                depth += 1
                if tab_stack:
                    skip_mask[j] = 1
                else:
                    in_math[j] = 1
                j += 1
                continue
            if c == "}":
                depth -= 1
                if depth == 0:
                    skip_mask[j] = 1
                    return j + 1
                if tab_stack:
                    skip_mask[j] = 1
                else:
                    in_math[j] = 1
                j += 1
                continue
            if tab_stack:
                skip_mask[j] = 1
            else:
                in_math[j] = 1
            j += 1
        return j

    i = 0
    while i < n:
        ch = tex[i]
        if ch == "%":
            end = tex.find("\n", i)
            end = n if end == -1 else end
            skip_mask[i:end] = b"\x01" * (end - i)
            i = end
            continue
        if ch == "\\":
            m_env = re.match(r"\\(begin|end)\s*\{(tabular\*?)\}", tex[i:])
            if m_env:
                end_pos = i + m_env.end()
                skip_mask[i:end_pos] = b"\x01" * (end_pos - i)
                if m_env.group(1) == "begin":
                    tab_stack += 1
                else:
                    tab_stack = max(0, tab_stack - 1)
                i = end_pos
                continue
            m_menv = re.match(
                r"\\(begin|end)\s*\{((?:equation|align|gather|multline|flalign|alignat|eqnarray|displaymath)\*?)\}",
                tex[i:],
            )
            if m_menv:
                end_pos = i + m_menv.end()
                skip_mask[i:end_pos] = b"\x01" * (end_pos - i)
                if m_menv.group(1) == "begin":
                    math_env_stack += 1
                else:
                    math_env_stack = max(0, math_env_stack - 1)
                i = end_pos
                continue
            m_em = re.match(r"\\ensuremath\s*\{", tex[i:])
            if m_em:
                i = _scan_ensuremath(i, i + m_em.end())
                continue
            if i + 1 < n and tex[i + 1] in "([":
                delim = "\\)" if tex[i + 1] == "(" else "\\]"
                i = _scan_math_span(i, 2, delim)
                continue
            if math_env_stack and not tab_stack:
                m_tb_top = _math_tbox_re.match(tex[i:])
                if m_tb_top:
                    i = _scan_textbox_in_math(i, i + m_tb_top.end())
                    continue
            step = min(2, n - i)
            if tab_stack:
                skip_mask[i : i + step] = b"\x01" * step
            elif math_env_stack:
                in_math[i : i + step] = b"\x01" * step
            i += step
            continue
        if tab_stack:
            skip_mask[i] = 1
            i += 1
            continue
        if ch == "$":
            delim = "$$" if tex.startswith("$$", i) else "$"
            i = _scan_math_span(i, len(delim), delim)
            continue
        if math_env_stack:
            in_math[i] = 1
        i += 1
    return in_math, skip_mask
_PERCENT_SUFFIX = re.compile(
    r"(?P<macro>\\val\{(?P<key>[^{}]+)\})(?:\s*\\?%|\s+percent\b)"
)
#: Phase 1i round 1 (ho_cau P4 apa_p_zero): a literal p value typed as
#: "p = 0.000" is rewritten to the APA floor.  The recorded ho_cau row is NOT
#: this case -- its printed 0.000 is a post-matching |SMD| table cell -- but
#: the prose rule must still cover a Writer-typed literal.
_P_ZERO_LITERAL = re.compile(r"(?<![\w.])p\s*[=:]\s*0?\.000(?![\d])")
_FROM_TO_RANGE = re.compile(
    r"\bfrom\s+(?P<a>\\val\{(?P<k1>[^{}]+)\})"
    r"(?P<atail>[^.;]{0,80}?)\s+to\s+"
    r"(?P<b>\\val\{(?P<k2>[^{}]+)\})(?P<btail>[^.;]{0,60})"
)


def normalize_tex_units(
    tex: str, entries: list[NumberEntry]
) -> tuple[str, dict[str, Any]]:
    """Apply the section 4.1 unit rules to a manuscript before the compile.

    Three deterministic rewrites, each recorded:
    * a Writer-typed percent escape (or the word "percent") after a percentage
      macro is
      dropped -- the unit now comes from the key, so keeping the typed unit
      would print it twice;
    * "p = \val{key}" becomes "p < \val{key}" when the recorded p is below
      .001 (the macro renders "< .001", so "p = < .001" is never printed);
    * a "from X ... to Y" range whose two endpoints render the same prints one
      endpoint ("at X ... and ...") -- the J13/I16 no-empty-ranges rule.
    """
    record: dict[str, Any] = {
        "ran": True,
        "percent_unit_removed": 0,
        "p_value_sign": 0,
        "empty_ranges": 0,
        "p_zero_literal": 0,
        "proportion_to_percentage": 0,
        "rewrites": [],
    }
    text = str(tex or "")
    percent = percent_keys(entries)
    pct_gt1_keys = {
        entry.key
        for entry in entries
        if entry.kind == PERCENT and abs(float(entry.value)) > 1.0
    }
    unit_interval_keys = {
        entry.key
        for entry in entries
        if entry.kind in (BOUNDED, FIT, P_VALUE) and 0.0 <= abs(float(entry.value)) <= 1.0
    }
    small_p = {
        entry.key
        for entry in entries
        if entry.kind == P_VALUE and 0.0 <= float(entry.value) < 0.001
    }
    rendered = {entry.key: entry.rendered for entry in entries}

    def _percent(match: re.Match[str]) -> str:
        if match.group("key").strip() not in percent:
            return match.group(0)
        record["percent_unit_removed"] += 1
        return match.group("macro")

    def _p_sign(match: re.Match[str]) -> str:
        if match.group("key").strip() not in small_p:
            return match.group(0)
        record["p_value_sign"] += 1
        # The macro renders three decimals (".000" for p = 0.0004); the
        # manuscript prints the APA floor instead, as a literal so no
        # "p = < .001" can be produced.
        return match.group("lhs") + " < .001"

    def _range(match: re.Match[str]) -> str:
        first = match.group("k1").strip()
        second = match.group("k2").strip()
        if first not in rendered or second not in rendered:
            return match.group(0)
        if rendered[first] != rendered[second]:
            return match.group(0)
        tail = (match.group("btail") or "").strip()
        replacement = "at " + match.group("a") + (match.group("atail") or "")
        if tail:
            replacement += " and " + tail
        record["empty_ranges"] += 1
        record["rewrites"].append({"from": match.group(0), "to": replacement})
        return replacement

    text = _PERCENT_SUFFIX.sub(_percent, text)
    from src import registry_resolver as _rr_b71

    if _rr_b71.active() is not None:
        small_p_gen = {
            k for k in small_p if ".thresholds." not in k and ".rule." not in k
        }
        if small_p_gen:
            in_math_m, skip_m = _b71_math_and_skip_masks(text)

            def _p_sign_gen_math(match: re.Match[str]) -> str:
                mpos = match.start("macro")
                if (
                    not in_math_m[match.start()]
                    or not in_math_m[mpos]
                    or any(skip_m[k] for k in range(match.start(), match.end()))
                ):
                    return match.group(0)
                if match.group("key").strip() not in small_p_gen:
                    return match.group(0)
                record["p_value_sign"] += 1
                pre_amp = " & " if match.group("amp1") else " "
                post_amp = " & " if match.group("amp2") else " "
                return match.group("lhs") + pre_amp + "<" + post_amp + ".001"

            text = _P_SIGN_GEN_MATH.sub(_p_sign_gen_math, text)
            in_math_m, skip_m = _b71_math_and_skip_masks(text)

            def _p_sign_gen_outside(match: re.Match[str]) -> str:
                mpos = match.start("macro")
                if in_math_m[mpos]:
                    return match.group(0)
                if match.group("em_box") is not None:
                    if skip_m[match.start("lhs_em")] or any(
                        skip_m[k] for k in range(match.end("em_box"), match.end())
                    ):
                        return match.group(0)
                elif any(skip_m[k] for k in range(match.start(), match.end())):
                    return match.group(0)
                if match.group("key").strip() not in small_p_gen:
                    return match.group(0)
                lhs_txt = (
                    match.group("lhs_m")
                    or match.group("lhs_em")
                    or match.group("lhs_b")
                    or "p"
                )
                record["p_value_sign"] += 1
                return "$" + lhs_txt + " < .001$"

            text = _P_SIGN_GEN_OUTSIDE.sub(_p_sign_gen_outside, text)
            in_math_m, skip_m = _b71_math_and_skip_masks(text)

            def _p_sign_gen_split_left(match: re.Match[str]) -> str:
                mpos = match.start("macro")
                if in_math_m[mpos]:
                    return match.group(0)
                if match.group("em_sm") is not None:
                    if skip_m[match.start("lhs_sem")] or any(
                        skip_m[k] for k in range(match.end("em_sm"), match.end())
                    ):
                        return match.group(0)
                elif any(skip_m[k] for k in range(match.start(), match.end())):
                    return match.group(0)
                if match.group("key").strip() not in small_p_gen:
                    return match.group(0)
                lhs_txt = match.group("lhs_sm") or match.group("lhs_sem") or "p"
                record["p_value_sign"] += 1
                return "$" + lhs_txt + " < .001$"

            text = _P_SIGN_GEN_SPLIT_LEFT.sub(_p_sign_gen_split_left, text)
            in_math_m, skip_m = _b71_math_and_skip_masks(text)

            def _p_sign_gen_split_right(match: re.Match[str]) -> str:
                if match.group("lhs_pb") is not None and in_math_m[match.start("lhs_pb")]:
                    return match.group(0)
                if match.group("macro_m") is not None:
                    m_lo, m_hi = match.start("macro_m"), match.end("macro_m")
                    key_s = match.group("key_m").strip()
                    if any(skip_m[k] for k in range(match.start(), match.end())):
                        return match.group(0)
                else:
                    m_lo, m_hi = match.start("macro_em"), match.end("macro_em")
                    key_s = match.group("key_em").strip()
                    if any(skip_m[k] for k in range(match.start(), match.start("em_rhs"))) or any(
                        skip_m[k] for k in range(m_lo, m_hi)
                    ):
                        return match.group(0)
                if not in_math_m[m_lo] or key_s not in small_p_gen:
                    return match.group(0)
                lhs_txt = match.group("lhs_pm") or match.group("lhs_pb") or "p"
                record["p_value_sign"] += 1
                return "$" + lhs_txt + " < .001$"

            text = _P_SIGN_GEN_SPLIT_RIGHT.sub(_p_sign_gen_split_right, text)
            in_math_m, skip_m = _b71_math_and_skip_masks(text)

            def _p_prose_val_gen(match: re.Match[str]) -> str:
                mpos = match.start("macro")
                if in_math_m[mpos] or any(skip_m[k] for k in range(match.start(), match.end())):
                    return match.group(0)
                if match.group("key").strip() not in small_p_gen:
                    return match.group(0)
                record["p_value_sign"] += 1
                cop = match.group("cop")
                if cop:
                    cop_lc = cop.lower()
                    if cop_lc in ("is", "was", "are", "were"):
                        cop_out = cop_lc
                    elif cop_lc == "equal":
                        cop_out = "are"
                    elif cop_lc == "equals":
                        cop_out = "is"
                    else:
                        pre_subj_eq = text[max(0, match.start() - 140) : match.start()]
                        is_pl = match.group("val_n").lower().endswith("s") or bool(
                            re.search(r"\bboth\b[^.!?;:]{0,120}\band\b", pre_subj_eq, re.IGNORECASE)
                        )
                        cop_out = "were" if is_pl else "was"
                    return f"{match.group('pre')} {cop_out} below $.001$"
                return f"{match.group('pre')} below $.001$"

            text = _P_PROSE_VALUE_GEN.sub(_p_prose_val_gen, text)
            in_math_m, skip_m = _b71_math_and_skip_masks(text)

            def _p_prose_item_gen(match: re.Match[str]) -> str:
                mpos = match.start("macro")
                if in_math_m[mpos] or any(skip_m[k] for k in range(match.start(), match.end())):
                    return match.group(0)
                if any(in_math_m[k] for k in range(match.start("pre"), match.end("pre"))):
                    return match.group(0)
                if match.group("key").strip() not in small_p_gen:
                    return match.group(0)
                record["p_value_sign"] += 1
                if match.group("at_w"):
                    return f"{match.group('pre')} ($p < .001$)"
                return f"{match.group('pre')} {match.group('vh')} $p < .001$"

            text = _P_PROSE_ITEM_AT_GEN.sub(_p_prose_item_gen, text)
            in_math_m, skip_m = _b71_math_and_skip_masks(text)

            def _p_prose_paren_gen(match: re.Match[str]) -> str:
                mpos = match.start("macro")
                if in_math_m[mpos] or any(skip_m[k] for k in range(match.start(), match.end())):
                    return match.group(0)
                if match.group("key").strip() not in small_p_gen:
                    return match.group(0)
                record["p_value_sign"] += 1
                return "($p < .001$)"

            text = _P_PROSE_PAREN_GEN.sub(_p_prose_paren_gen, text)
    else:
        text = _P_SIGN.sub(_p_sign, text)
    text = _FROM_TO_RANGE.sub(_range, text)

    def _p_zero(match: re.Match[str]) -> str:
        record["p_zero_literal"] += 1
        return "p < .001"

    text = _P_ZERO_LITERAL.sub(_p_zero, text)

    if pct_gt1_keys:
        prop_re = re.compile(
            r"((?<!\\)%[^\n]*|\\(?:val|label|[A-Za-z]*ref|[A-Za-z]*cite[A-Za-z]*)\{[^{}]*\})"
            r"|\b([Pp])roportions?\b(?!\s+to\b)"
        )
        mask = re.sub(r"(?<!\\)%[^\n]*", lambda m: " " * len(m.group(0)), text)
        mask = re.sub(
            r"\\(?:val|label|[A-Za-z]*ref|[A-Za-z]*cite[A-Za-z]*)\{[^{}]*\}",
            lambda m: "x" * len(m.group(0)),
            mask,
        )
        mask = re.sub(r"\.(?=\d)", "d", mask)
        mask = re.sub(
            r"\b(?:U\.S\.|U\.K\.|e\.g\.|i\.e\.|vs\.|cf\.|et\s+al\.|al\.|Fig\.|Figs\.|Tab\.|Eq\.|Eqs\.)",
            lambda m: m.group(0).replace(".", "d"),
            mask,
        )
        sep_re = re.compile(r"(?<=[.!?])\}?\s+|\n[ \t]*\n")
        sent_parts: list[str] = []
        cur = 0
        for sm in sep_re.finditer(mask):
            sent_parts.append(text[cur:sm.start()])
            sent_parts.append(text[sm.start():sm.end()])
            cur = sm.end()
        sent_parts.append(text[cur:])
        rebuilt: list[str] = []
        for part in sent_parts:
            if not part:
                continue
            uncommented = re.sub(r"(?<!\\)%[^\n]*", "", part)
            if not uncommented.strip():
                rebuilt.append(part)
                continue
            used_keys = [m.strip() for m in _VAL_USE.findall(uncommented)]
            if (
                used_keys
                and any(k in pct_gt1_keys for k in used_keys)
                and not any(k in unit_interval_keys for k in used_keys)
            ):
                def _prop_sub(m: re.Match[str]) -> str:
                    if m.group(1) is not None:
                        return m.group(1)
                    cap = m.group(2)
                    plural = m.group(0).lower().endswith("s")
                    record["proportion_to_percentage"] += 1
                    base_word = "ercentages" if plural else "ercentage"
                    return ("P" if cap == "P" else "p") + base_word

                part = prop_re.sub(_prop_sub, part)
            rebuilt.append(part)
        text = "".join(rebuilt)
    return text, record


def verified_numbers_block(
    entries: list[NumberEntry],
    limit: int = 600,
    notes: Optional[dict[str, str]] = None,
    describes: Optional[dict[str, str]] = None,
) -> str:
    """Prompt block: key -> meaning -> value -> type.

    The meaning column is what the hashed names lacked. A model choosing a key
    for "the female sample size" can read that an item-total correlation is not
    one.

    ``notes`` (src/fact_position.position_notes, the fix trial of 2026-11-10)
    maps a key to the record its value is a field of and, for a list computed
    on a grid, to its grid point. A note goes into the note column after any
    caveat, and one more rule is printed under the table. Without notes the
    block is what it was, byte for byte; the Writer passes notes, so every
    caller that goes through the Writer now gets them.

    ``describes`` (src/fact_position.describes_overrides, the fix trial of
    2026-11-13) maps a key to the words of its "describes" cell where the
    key's path alone misleads. Without it, or for a key it does not name, the
    cell is what the path gives, as before.
    """
    if not entries:
        return (
            "## Verified numbers\n"
            "No numbers were derived from this run's artifacts. Do not report "
            "any numeric result; state that the analysis produced none."
        )
    # Phase 1j WP3: each key is a typed fact. Its role (estimate, se,
    # interval_bound, threshold, n, rate, difference, fit, p) and the group it
    # describes come from src/fact_sheet.py, built by code from the artifact
    # path; a sentence's role words must agree with them (the role check reads
    # the manuscript after the Writer).
    from src.fact_sheet import fact_population, fact_role

    lines = [
        "## Verified numbers (cite the key exactly, inside \\val{...})",
        "Every key below is defined in numbers.tex. Unknown keys fail the "
        "compile. If a quantity you want is not here, describe it without a "
        "number rather than inventing one.",
        "",
        "| key | meaning | value | type | role | describes | note |",
        "|---|---|---|---|---|---|---|",
    ]
    notes = notes or {}
    placed = False
    for entry in entries[:limit]:
        role = fact_role(entry.source, entry.kind)
        population = fact_population(entry.source).replace("_", " ")
        override = str((describes or {}).get(entry.key) or "").strip()
        if override:
            population = override
        note = entry.caveat
        position = str(notes.get(entry.key) or "").strip()
        if position:
            placed = True
            note = (note + "; " + position) if note else position
        lines.append(
            f"| {entry.key} | {entry.label} | {entry.rendered} | {entry.kind} "
            f"| {role} | {population} | {note} |"
        )
    if len(entries) > limit:
        lines.append(
            f"| ... | {len(entries) - limit} further keys | | | | | |"
        )
    lines += [
        "",
        "Never write a numeral that is not a key above. A count is an integer "
        "with separators; a value that cannot exceed 1 has no leading zero. "
        "A key whose note says UNVALIDATED must be described as unvalidated "
        "in the same sentence.",
        "Bind a key only in its role and for the group it describes: a rate of "
        "the analytic sample is not a rate \"of the treated\"; an observed "
        "statistic is not a threshold; only a key whose role is threshold may "
        "be called a threshold, cutoff or criterion, and only for the statistic "
        "it judges; a confidence interval binds interval_bound keys.",
    ]
    if placed:
        lines.append(
            "A note is computed from the record. \"item ...\" (or factor, "
            "variable, level, step, group) names the record a value is a field "
            "of. \"at theta grid = ...\" gives the grid point a value belongs to, "
            "with that grid point's key when it is in this table; \"grid point k "
            "of N\" marks a grid point itself; \"highest of the N ... values\" and "
            "\"lowest of the N ... values\" mark the largest and the smallest "
            "value of that one list. A sentence that says which item or group a "
            "value belongs to, where on the grid a value sits, or where that "
            "list peaks must agree with these notes. A numeral inside a note is "
            "there for your reading: print a number only through its key."
        )
    return "\n".join(lines)


def check_macro_usage(paper_tex: str, entries: list[NumberEntry]) -> dict[str, Any]:
    """Reconcile the manuscript's \val keys against this run's definitions."""
    defined = [entry.key for entry in entries]
    defined_set = set(defined)
    used = _VAL_USE.findall(paper_tex or "")
    used_set = set(used)
    unknown = sorted(used_set - defined_set)
    unused = sorted(defined_set - used_set)
    return {
        "defined": len(defined_set),
        "used": len(used_set),
        "unknown": unknown,
        "unused": unused,
        "ok": not unknown,
        "entries": entries,
    }


#: Words that commit a sentence to a particular kind of quantity. Used by the
#: binding check to notice that a key of one type is being described as another.
_KIND_WORDS = {
    COUNT: re.compile(
        r"\b(n|N|count|number of|participants|students|sample of|females?|males?|"
        r"observations|rows|items)\b"
    ),
    P_VALUE: re.compile(r"\bp\b|\bsignifican\w*\b"),
    FIT: re.compile(r"\b(CFI|TLI|RMSEA|SRMR|fit)\b"),
    BOUNDED: re.compile(r"\b(r|R2|R²|correlation|loading|proportion|AUC|reliab\w*)\b"),
}

#: Group labels a number can be bound to. Deliberately a closed list of the
#: labels this pipeline's datasets use; anything else is not a claim.
_GROUP_LABELS = (
    "Female|Male|Women|Men|Girls|Boys|White|Black|Hispanic|Asian|Other|Total"
)


def _codebook_group_labels_for_key(
    key: str, data_report: Optional[Mapping[str, Any]]
) -> set[str]:
    """Return lowercase group labels mapped by data_report.value_labels for a coded group count key."""
    if not isinstance(data_report, Mapping):
        return set()
    vlabels = data_report.get("value_labels")
    if not isinstance(vlabels, Mapping):
        return set()
    parts = str(key or "").split(".")
    gvar = ""
    code_seg = ""
    for idx in range(len(parts) - 2):
        if parts[idx] in ("P5_dif", "P6_invariance", "P6_invariance_numeric_sensitivity"):
            if idx + 3 < len(parts) and parts[idx + 2] in ("groups", "group_counts"):
                gvar = parts[idx + 1]
                code_seg = parts[idx + 3]
                break
        if parts[idx] in ("grouping_level_counts", "category_counts") and idx + 2 < len(parts):
            gvar = parts[idx + 1]
            code_seg = parts[idx + 2]
            break
    if not gvar or not code_seg:
        return set()
    vinfo = vlabels.get(gvar)
    if not isinstance(vinfo, Mapping):
        return set()
    candidates = {code_seg}
    if re.fullmatch(r"-?\d+", code_seg):
        candidates.add(code_seg + ".0")
    elif re.fullmatch(r"-?\d+\.0+", code_seg):
        candidates.add(code_seg.split(".", 1)[0])
    mapped: set[str] = set()
    for map_field in ("registry_codebook_codes", "codebook_codes", "real_value_labels"):
        cmap = vinfo.get(map_field)
        if not isinstance(cmap, Mapping):
            continue
        for rk, rv in cmap.items():
            if str(rk).strip() in candidates and isinstance(rv, str) and rv.strip():
                low = rv.strip().lower()
                mapped.add(low)
                if low in ("female", "females", "woman", "women", "girl", "girls"):
                    mapped.update({"female", "women", "girls"})
                elif low in ("male", "males", "man", "men", "boy", "boys"):
                    mapped.update({"male", "men", "boys"})
                cleaned_low = re.sub(r"\bnon[-\s]+[a-z]+\b", " ", low)
                for tok in re.findall(r"[a-z]+", cleaned_low):
                    if tok in ("white", "black", "hispanic", "asian", "other"):
                        mapped.add(tok)
    return mapped


def binding_findings(
    paper_tex: str,
    entries: list[NumberEntry],
    *,
    window: int = 70,
    data_report: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    r"""Sentences whose wording contradicts the type of the key they cite.

    Advisory by construction, and deliberately narrow. The first version read
    the whole sentence, so "the analytic sample of \val{...analytic_n}
    students" fired whenever the same sentence also mentioned an estimate:
    17 of 19 findings on the Phase 1 archive were false positives. A binding
    contradiction is an ASSIGNMENT -- "R2 = \val{<count>}" -- so the check
    now looks for one, in a short window around the key.
    """
    from src import registry_resolver as _rr_num_b67

    gen_binding_active = _rr_num_b67.active() is not None
    by_key = {entry.key: entry for entry in entries}
    findings: list[dict[str, Any]] = []
    pattern = r"\\vals*{([^{}]*)}"
    for match in re.finditer(pattern, paper_tex or ""):
        key = match.group(1).strip()
        entry = by_key.get(key)
        if entry is None:
            continue
        before = (paper_tex or "")[max(0, match.start() - window): match.start()]
        after = (paper_tex or "")[match.end(): match.end() + window]
        sentence = (before + match.group(0) + after).strip()

        if entry.kind == COUNT:
            # "R2 = <count>", "beta: <count>" -- a statistic assigned a count.
            if re.search(
                r"(R2|R\u00b2|R\\^2|\\beta|beta|SE|OR|RMSEA|CFI|TLI|p)\s*"
                r"[=:<>]\s*$",
                before,
            ):
                findings.append(
                    {
                        "code": "NUM_BINDING_COUNT_AS_STATISTIC",
                        "key": key,
                        "sentence": sentence[:240],
                        "why": "a count key is assigned to a statistic",
                    }
                )
        elif re.search(r"\b(n|N|sample size)\s*[=:]\s*$", before):
            findings.append(
                {
                    "code": "NUM_BINDING_STATISTIC_AS_COUNT",
                    "key": key,
                    "sentence": sentence[:240],
                    "why": "a bounded/fit key is assigned to a sample size",
                }
            )

        # A group label next to the number binds it to that group. This is the
        # real defect from Phase 1: "Female = \numResultsMeasurement
        # ResultsPCttItemhgdkem" cited an item-total n as a group count. The
        # key must be a count AND carry the label.
        if gen_binding_active:
            before_label_re = r"(?<![A-Za-z}$]-)\b(" + _GROUP_LABELS + r")\s*[=:]\s*$"
            is_reliability_total = bool(
                re.search(
                    r"(?:omega|\\omega|alpha|\\alpha)\s*(?:[-\u2013\u2014]+\s*|\s+)total\s*[=:]\s*$",
                    before,
                    re.IGNORECASE,
                )
            )
        else:
            before_label_re = r"\b(" + _GROUP_LABELS + r")\s*[=:]\s*$"
            is_reliability_total = False
        label_match = (
            None
            if is_reliability_total
            else re.search(before_label_re, before, re.IGNORECASE)
        ) or re.search(
            r"^\s*(" + _GROUP_LABELS + r")\b", after, re.IGNORECASE
        )
        if label_match:
            label = label_match.group(1)
            codebook_matches = _codebook_group_labels_for_key(entry.source or entry.key, data_report)
            if entry.kind != COUNT or (
                label.lower() not in entry.key.lower()
                and label.lower() not in codebook_matches
            ):
                findings.append(
                    {
                        "code": "NUM_BINDING_GROUP_LABEL",
                        "key": key,
                        "sentence": sentence[:240],
                        "why": (
                            f"the sentence labels this number {label!r} but the "
                            f"key is a {entry.kind} that does not name that group"
                        ),
                    }
                )
    return findings


def abstract_bare_numeral_findings(tex: str) -> list[dict[str, Any]]:
    """Numerals in the abstract that do not come from a key (§6).

    The abstract is the part of a paper most likely to be read and least likely
    to be checked. If a number appears there inside \val{...} it is bound to
    the artifact; if it is typed, nothing ties it to anything.
    """
    from src.manuscript_linter import _extract_abstract

    abstract = _extract_abstract(tex or "")
    if not abstract:
        return []
    stripped = _VAL_USE.sub(" ", abstract)
    stripped = re.sub(
        r"\\(?:cite|parencite|textcite|ref|label)\s*\{[^{}]*\}", " ", stripped
    )
    # Math is notation, not a reported study number. "pseudo-$R^2$" made the
    # abstract guard see a bare numeral "2" and fail the Writer closed; strip
    # inline/display math (and TeX math commands) before scanning for typed
    # study numerals.
    stripped = re.sub(r"\$[^$]*\$", " ", stripped)
    stripped = re.sub(r"\\ensuremath\s*\{[^{}]*\}", " ", stripped)
    # LaTeX notation is not a reported number: R-squared written as
    # R\textsuperscript{2} is notation, not the numeral 2 (it failed a whole
    # psychometrics cell closed in the first evaluation batch).
    stripped = re.sub(r"\\textsuperscript\s*\{[^{}]*\}", " ", stripped)
    stripped = re.sub(r"\\textsubscript\s*\{[^{}]*\}", " ", stripped)
    stripped = re.sub(r"\^\{[^{}]*\}", " ", stripped)
    # APA p-value thresholds are a reporting convention, not study estimates.
    stripped = re.sub(
        r"\bp\s*[<>=]\s*-?\d*\.?\d+(?:\s*[\u2013-]\s*\d*\.?\d+)?",
        " ",
        stripped,
    )
    stripped = re.sub(r"\\\((?:.|\n)*?\\\)", " ", stripped)
    stripped = re.sub(r"\\\[(?:.|\n)*?\\\]", " ", stripped)
    # Reporting/design notation that is not a study estimate:
    #   95% / 90% / 99% confidence conventions, "Wave 4" cohort labels,
    #   "Grade 9" cohort labels, and survey variable names (X4EVRATNDCLG).
    stripped = re.sub(
        r"\b(?:90|95|99|80)\s*(?:\\?%|percent\b)", " ", stripped, flags=re.IGNORECASE
    )
    stripped = re.sub(
        r"\b(?:wave|grade|round|cycle)[-\s~]*\d+\b", " ", stripped, flags=re.IGNORECASE
    )
    from src import registry_resolver as _rr_abs_bn

    if _rr_abs_bn.active() is not None:
        stripped = re.sub(
            r"\b(?:(?:wave|grade|round|cycle|cohort)[-\s~]*\d+"
            r"|\d+(?:st|nd|rd|th)(?:-+|\s+|\s*\\textendash(?:\{\})?\s*)"
            r"(?:grade|wave|round|cycle)(?:s|r|rs)?)\b",
            " ",
            stripped,
            flags=re.IGNORECASE,
        )
    stripped = re.sub(r"\b[SPX]\d+[A-Za-z_][A-Za-z0-9_]*\b", " ", stripped)
    # Instrument notation: "4-point Likert items" is a scale description, not
    # a study estimate (it failed a psychometric abstract closed).
    stripped = re.sub(r"\b\d+[\s-]?point\b", " ", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\b[A-Z]{2,}[:-]?\s?\d{2,4}\b", " ", stripped)
    bare = re.findall(r"(?<![A-Za-z0-9])[0-9][0-9,.]*", stripped)
    # A cohort year is a name, not a result. "HSLS:09" is not a numeral.
    bare = [
        token
        for token in bare
        if not re.fullmatch(r"(?:19|20)\d{2}", token.rstrip(".,"))
    ]
    if not bare:
        return []
    return [
        {
            "code": "NUM_ABSTRACT_BARE_NUMERAL",
            "numerals": bare[:10],
            "count": len(bare),
        }
    ]


def subgroup_sum_findings(
    entries: list[NumberEntry],
) -> list[dict[str, Any]]:
    """Group counts that do not add up to a reported total.

    Pairs <prefix>.<group>.n against <prefix>.n_total when both exist; the
    same shape a registry's category_counts produces.
    """
    groups: dict[str, list[NumberEntry]] = {}
    totals: dict[str, NumberEntry] = {}
    for entry in entries:
        parts = entry.key.split(".")
        if len(parts) < 2:
            continue
        leaf = parts[-1].lower()
        if leaf in ("n", "count") and entry.kind == COUNT and len(parts) >= 2:
            # The group label is the second-to-last segment, so the family is
            # everything above it: ...category_counts.bys_a.Female.n groups
            # with ...category_counts.bys_a.Male.n.
            groups.setdefault(".".join(parts[:-2]), []).append(entry)
        if leaf in ("n_total", "total", "n_all") and entry.kind == COUNT:
            totals[".".join(parts[:-1])] = entry
    findings: list[dict[str, Any]] = []
    for prefix, members in groups.items():
        # The total can sit at any ancestor level (data_report.n_total above
        # data_report.category_counts.bys_a.Female.n); take the closest one.
        total = None
        probe = prefix
        while probe:
            if probe in totals:
                total = totals[probe]
                break
            if "." not in probe:
                break
            probe = probe.rsplit(".", 1)[0]
        if total is None or len(members) < 2:
            continue
        summed = sum(int(round(m.value)) for m in members)
        if summed != int(round(total.value)):
            findings.append(
                {
                    "code": "NUM_SUBGROUP_SUM_MISMATCH",
                    "prefix": prefix,
                    "summed": summed,
                    "total": int(round(total.value)),
                    "members": [m.key for m in members],
                }
            )
    return findings


def identical_value_findings(
    entries: list[NumberEntry], minimum_meaning_distance: int = 3
) -> list[dict[str, Any]]:
    """Different quantities reported with exactly the same value.

    Not an error by itself (two counts really can be equal), which is why it
    is advisory. It catches the failure where one macro is pasted into two
    places, or where a column is copied: the values match to every decimal and
    the labels have nothing to do with each other.
    """
    findings: list[dict[str, Any]] = []
    seen: dict[float, NumberEntry] = {}
    for entry in sorted(entries, key=lambda e: e.key):
        if entry.kind == COUNT and entry.value < 10:
            continue  # small integers collide by chance all the time
        if entry.value in (0.0, 1.0, -1.0):
            continue  # sentinel and boundary values repeat by construction
        marker = round(entry.value, 6)
        other = seen.get(marker)
        if other is None:
            seen[marker] = entry
            continue
        shared = set(other.key.split(".")) & set(entry.key.split("."))
        if len(shared) < minimum_meaning_distance:
            findings.append(
                {
                    "code": "NUM_IDENTICAL_VALUES",
                    "keys": [other.key, entry.key],
                    "value": entry.value,
                }
            )
    return findings
