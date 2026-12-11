"""Phase 1g section 7.2 I34: abstract primary-result markers and fallback.

The Abstract contract used a fixed marker vocabulary.  Two production runs
showed why that cannot work:

* ho_psy_efficacy_r1/r2 state the declared primary result, the graded-response
  model's *marginal reliability* (a scalar with no interval), and the fixed
  vocabulary had no reliability/information term, so the fact fired on a
  correct abstract; r2 then also had a bogus interval sentence inserted from
  another quantity's figure metadata;
* rev0_CAL_r1 states the declared primary result with *loadings* keys, and the
  whole-segment matcher compared "loadings" against the marker "loading".

This module derives the accepted primary-result markers from the *type* of the
locked spec's declared primary key - reliability, information, loadings, fit or
an effect with its interval - and matches on word stems.  The deterministic
fallback uses the first resolvable scalar key of a declared primary type, with
that key's own interval when one is recorded and none otherwise; it never
borrows an interval from another quantity.

Public API:
    primary_result_types(spec) -> tuple[str, ...]
    markers_for_types(types) -> dict[str, tuple[str, ...]]
    classify_result_key(key) -> Optional[str]
    abstract_span(tex) / abstract_text(tex) / abstract_val_keys(abstract_tex)
    abstract_primary_state(tex, spec) -> dict
    ensure_abstract_primary_result(tex, output_dir, log=None) -> (tex, record)
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from typing import Any

#: The supported primary-result types, most specific first.
RESULT_TYPES: tuple[str, ...] = (
    "reliability",
    "information",
    "loadings",
    "dif",
    "fit",
    "effect",
)

#: Markers per type.  Matching is on word stems: a marker matches a key
#: segment that equals it or extends it with a plural/derivational suffix
#: ("loading" matches "loadings"; "estimate" matches "estimates").  Short
#: tokens (<= 3 chars: ate/att/atc/df/ci/aic/bic) must match a whole segment.
_TYPE_MARKERS: dict[str, tuple[str, ...]] = {
    "reliability": (
        "reliability",
        "omega",
        "alpha",
        "cronbach",
        "consistency",
        "icc",
        "information_function",  # never a bare "information": see below
    ),
    "information": (
        "information",
        "test_information",
        "theta_grid",
    ),
    "loadings": (
        "loading",
        "loadings",
        "lambda",
    ),
    "dif": (
        "dif",
    ),
    "fit": (
        "fit",
        "cfi",
        "tli",
        "rmsea",
        "srmr",
        "chisq",
        "chi2",
        "chi_square",
        "df",
        "aic",
        "bic",
        "invariance",
        "configural",
        "metric",
        "scalar",
        "level",
        "delta_cfi",
        "delta_rmsea",
    ),
    "effect": (
        "estimate",
        "estimates",
        "ate",
        "att",
        "atc",
        "coef",
        "coefficient",
        "beta",
        "effect",
        "difference",
        "gain",
        "auc",
        "accuracy",
        "f1",
        "correlation",
        "mean_difference",
        "policy_value",
        "value_gain",
        "point_estimate",
        "marginal_effect",
        "odds_ratio",
        "hazard_ratio",
        "irr",
    ),
}

#: A bare "information" segment is ordinary prose ("information"), so the
#: information type additionally requires a test/IRT context segment.  The
#: spec-declared paths below are the context.
_INFORMATION_CONTEXT = frozenset({"test", "theta", "grm", "irt", "item"})

_INTERVAL_LOWER = ("ci_lower", "ci_low", "conf_int_lower", "lower", "lower_ci", "lo")
_INTERVAL_UPPER = ("ci_upper", "ci_high", "conf_int_upper", "upper", "upper_ci", "hi")

#: Types whose abstract statement must carry the interval (the spec wording:
#: "an effect with its interval").  The others are estimates of a single
#: quantity (a reliability, an information value, a loading, a fit index).
_INTERVAL_TYPES = frozenset({"effect"})

_SHORT_MARKER_MAX = 3

#: Leaf names that ARE a real model fit statistic (phase-1i round-3 fix). A
#: "fit"-typed key is only usable as the abstract's fit-index sentence when
#: its leaf names one of these, or when the leaf is itself a nested "fit"
#: block. Sample sizes, degrees of freedom, p-values and information criteria
#: are not fit indices: the round-2 psy_hsls abstract read
#: "The model fit index is <P6_invariance.X1SEX.group_counts.Female>" because
#: "invariance" classified the whole group_counts path as a fit quantity.
_REAL_FIT_STATISTIC_LEAVES = frozenset({
    "chi_square", "chi2", "chisq", "cfi", "tli", "rmsea", "srmr",
})

#: Path/leaf words that name a count or a decision coordinate, never a fit
#: statistic. group_counts/groups are the invariance ladder's sample sizes.
_NON_FIT_COUNT_SEGMENTS = frozenset({
    "group_counts", "groups", "n", "n_analyzed", "n_dropped_missing_group",
    "count", "counts", "df", "pvalue", "p_value", "aic", "bic",
})


def is_real_fit_statistic(key: str) -> bool:
    """True when a results/numbers key names a real model fit statistic.

    A fit-index sentence may bind only a fit statistic from the certified
    set (chi_square/chi2/chisq, cfi, tli, rmsea, srmr) or a scalar directly
    under a nested "fit" block. A count, sample size, degrees of freedom,
    p-value or information criterion is never a fit index, even when an
    ancestor segment says "fit"/"invariance" (round-2 psy_hsls: the fallback
    picked P6_invariance.X1SEX.group_counts.Female = 9,499 and the abstract
    read "The model fit index is 9,499").
    """
    segments = _segments(key)
    if not segments:
        return False
    leaf = segments[-1]
    if leaf in _NON_FIT_COUNT_SEGMENTS:
        return False
    if any(segment in _NON_FIT_COUNT_SEGMENTS for segment in segments):
        return False
    if leaf in _REAL_FIT_STATISTIC_LEAVES:
        return True
    return leaf == "fit"


def is_real_dif_statistic(key: str) -> bool:
    """True when a results/numbers key names a DIF effect-size scalar (delta_pseudo_r2)."""
    lowered = str(key or "").strip().lower()
    return lowered.endswith(".delta_pseudo_r2") or lowered == "delta_pseudo_r2"


def _segments(key: str) -> list[str]:
    return [segment for segment in re.split(r"[._\-\s]+", str(key or "").lower()) if segment]


def _stem_match(segment: str, marker: str) -> bool:
    """Stem matching: 'loading' matches 'loadings', 'estimate' -> 'estimates'."""
    if not segment or not marker:
        return False
    if len(marker) <= _SHORT_MARKER_MAX:
        return segment == marker
    return segment == marker or segment.startswith(marker)


def _matches_any(segments: Iterable[str], markers: Iterable[str]) -> bool:
    return any(_stem_match(segment, marker) for segment in segments for marker in markers)


#: Container words that say nothing about the quantity a key names.  Without
#: this, every "estimates.<model>.<detail>" key would classify as an effect
#: because its path contains "estimates" (the ITR r2 abstract's
#: estimates.M6.tree_depth is a detail, not the primary effect).
_GENERIC_SEGMENTS = frozenset({"results", "measurement_results", "estimates"})


def classify_result_key(key: str) -> str | None:
    """The primary-result type a numbers/results key names, else None.

    Ordered by specificity: a key that names both a reliability and an
    estimate ("marginal_reliability_estimate") is a reliability.  Container
    path words (results / measurement_results / estimates) are not evidence of
    a result type; the quantity words are.
    """
    segments = _segments(key)
    if not segments:
        return None
    segments = [segment for segment in segments if segment not in _GENERIC_SEGMENTS] or segments
    for result_type in ("reliability", "information", "loadings", "dif", "fit", "effect"):
        markers = _TYPE_MARKERS[result_type]
        if result_type == "information":
            has_marker = any(_stem_match(s, m) for s in segments for m in markers)
            if has_marker and (
                any(_stem_match(s, m) for s in segments for m in _INFORMATION_CONTEXT)
                or "information" in segments
            ):
                return "information"
            continue
        if _matches_any(segments, markers):
            return result_type
    return None


def _is_interval_key(key: str) -> bool:
    segments = _segments(key)
    return _matches_any(segments, _INTERVAL_LOWER) or _matches_any(segments, _INTERVAL_UPPER)


def _declared_keys(spec: dict[str, Any] | None) -> list[str]:
    if not isinstance(spec, dict):
        return []
    declaration = spec.get("primary_analysis")
    if isinstance(declaration, dict):
        keys = declaration.get("result_keys") or declaration.get("keys") or []
    else:
        keys = spec.get("primary_result_keys") or []
    if isinstance(keys, str):
        keys = [keys]
    out: list[str] = []
    for key in keys or []:
        text = str(key).strip()
        if not text:
            continue
        text = text.removeprefix("results.")
        if text not in out:
            out.append(text)
    return out


def _primary_label(spec: dict[str, Any] | None) -> str:
    if not isinstance(spec, dict):
        return ""
    declaration = spec.get("primary_analysis")
    if isinstance(declaration, dict):
        for field in ("label", "primary_result", "primary_estimand", "method"):
            value = declaration.get(field)
            if isinstance(value, str) and value.strip():
                return value
    for field in ("primary_result", "primary_estimand", "research_question"):
        value = spec.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def primary_result_types(spec: dict[str, Any] | None) -> tuple[str, ...]:
    """The accepted primary-result types derived from the locked spec.

    Declared result keys win (in declaration order), then the primary label.
    A spec that declares no primary analysis keeps the legacy contract:
    an estimate with an interval, or a fit index.
    """
    types: list[str] = []
    for key in _declared_keys(spec):
        result_type = classify_result_key(key)
        if result_type and result_type not in types:
            types.append(result_type)
    label = _primary_label(spec).lower()
    if label:
        for result_type in RESULT_TYPES:
            if result_type in types:
                continue
            if _matches_any(_segments(label), _TYPE_MARKERS[result_type]):
                types.append(result_type)
    if not types:
        return ("effect", "fit")
    return tuple(types)


def markers_for_types(types: Iterable[str]) -> dict[str, tuple[str, ...]]:
    return {name: _TYPE_MARKERS.get(name, ()) for name in types}


# ---------------------------------------------------------------------------
# Abstract text helpers
# ---------------------------------------------------------------------------


def abstract_span(tex: str) -> tuple[int, int] | None:
    """(start, end) of the abstract body, environment form or \abstract{}."""
    environment = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex or "", re.DOTALL
    )
    if environment is not None:
        return environment.start(1), environment.end(1)
    command = re.search(r"\\abstract\s*\{", tex or "")
    if command is None:
        return None
    index = command.end() - 1
    depth = 0
    position = index
    while position < len(tex):
        character = tex[position]
        if character == "\\":
            position += 2
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return index + 1, position
        position += 1
    return None


def abstract_text(tex: str) -> str | None:
    span = abstract_span(tex)
    return None if span is None else tex[span[0]: span[1]]


def abstract_val_keys(abstract_tex: str) -> list[str]:
    return [
        match.group(1).strip()
        for match in re.finditer(r"\\val\s*\{([^{}]*)\}", abstract_tex or "")
    ]


def _parent(key: str) -> str:
    return key.rsplit(".", 1)[0] if "." in key else ""


def _same_family(first: str, second: str) -> bool:
    """Two keys describe the same quantity when they share a parent path."""
    parent = _parent(first)
    return bool(parent) and parent == _parent(second)


def abstract_primary_state(tex: str | None, spec: dict[str, Any] | None) -> dict[str, Any]:
    """Does the abstract state the primary result the spec declares?

    Returns a JSON-able record:
        has_abstract, present_keys, matched_keys, matched_types,
        interval_keys, matched_interval_keys, primary_ok, interval_required,
        interval_ok, satisfied, missing
    """
    types = primary_result_types(spec)
    state: dict[str, Any] = {
        "has_abstract": False,
        "present_keys": [],
        "matched_keys": [],
        "matched_types": [],
        "interval_keys": [],
        "matched_interval_keys": [],
        "primary_ok": False,
        "interval_required": False,
        "interval_ok": False,
        "satisfied": False,
        "missing": [],
        "types": list(types),
    }
    body = abstract_text(tex or "")
    if body is None:
        state["missing"].append("abstract")
        return state
    state["has_abstract"] = True
    keys = abstract_val_keys(body)
    state["present_keys"] = list(keys)
    state["interval_keys"] = [key for key in keys if _is_interval_key(key)]
    for key in keys:
        if _is_interval_key(key):
            continue
        result_type = classify_result_key(key)
        if result_type in types:
            state["matched_keys"].append(key)
            if result_type not in state["matched_types"]:
                state["matched_types"].append(result_type)
    state["primary_ok"] = bool(state["matched_keys"])
    if not state["primary_ok"]:
        state["missing"].append(
            "a primary result key of type " + "/".join(types)
        )
        return state
    effect_keys = [
        key
        for key in state["matched_keys"]
        if classify_result_key(key) == "effect"
    ]
    required = bool(effect_keys) and all(
        classify_result_key(key) == "effect" for key in state["matched_keys"]
    )
    state["interval_required"] = required
    if required:
        own = [
            interval
            for interval in state["interval_keys"]
            if any(_same_family(interval, primary) for primary in effect_keys)
        ]
        state["matched_interval_keys"] = own
        state["interval_ok"] = bool(own)
        if not state["interval_ok"]:
            state["missing"].append("an interval key for the stated effect")
            return state
    else:
        # A non-effect statement needs no interval; any interval it carries is
        # reported but never required.
        state["interval_ok"] = True
    state["satisfied"] = True
    return state


# ---------------------------------------------------------------------------
# Deterministic fallback: first resolvable scalar key with its own interval
# ---------------------------------------------------------------------------


def _numbers_entries(output_dir: str) -> list[dict]:
    """(key, rendered) for every numbers.tex definition, in file order."""
    path = os.path.join(output_dir, "numbers.tex")
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return []
    entries: list[dict] = []
    for line in text.splitlines():
        macro = re.match(
            r"^\\expandafter\\newcommand\\csname num@(?P<key>.+?)\\endcsname"
            r"\{(?P<rendered>.*)\}$",
            line,
        )
        if macro:
            entries.append({"key": macro.group("key"), "rendered": macro.group("rendered")})
    return entries


def _entry_map(entries: list[dict]) -> dict[str, dict]:
    return {str(entry["key"]): entry for entry in entries}


def _resolve_exact(candidate: str, available: dict[str, dict]) -> str:
    if not candidate:
        return ""
    if candidate in available:
        return candidate
    for key in available:
        if key.endswith("." + candidate):
            return key
    return ""


#: Interval words that may appear in a key's leaf; everything else in the leaf
#: is the quantity the interval belongs to.
_INTERVAL_WORDS = frozenset(
    {"ci", "conf", "int", "interval", "lower", "upper", "low", "high", "bound", "bounds"}
)


def _resolve_container_prefix(prefix: str, available: dict[str, dict]) -> str:
    r"""The numbers.tex key prefix for a spec result path, root-insensitively.

    Phase 1h round-1 F7: a locked spec declares result keys RELATIVE to the
    results root ("measurement_results.P3_cfa.fit"), while numbers.tex keys are
    rooted ("results.measurement_results.P3_cfa.fit.cfi"). The old
    _child_scalars required a literal prefix match, so the abstract fallback
    could not resolve the declared CONTAINER keys and inserted nothing; the
    abstract_missing_primary_result fact fired on a run that had recorded the
    fit indices. A scalar key still resolves exactly; a container key resolves
    to the shortest full key that ends with "." + prefix.
    """
    if not prefix:
        return ""
    if prefix in available:
        return prefix
    if any(key.startswith(prefix + ".") for key in available):
        return prefix
    # The declared path is an INTERIOR segment of the rooted key:
    # "measurement_results.P3_cfa.fit" inside
    # "results.measurement_results.P3_cfa.fit.cfi". Find it on segment
    # boundaries and return the full prefix without the trailing separator.
    marker = "." + prefix + "."
    candidates: list[str] = []
    for key in available:
        index = key.find(marker)
        if index == -1:
            continue
        candidates.append(key[: index + len(marker) - 1])
    if not candidates:
        return ""
    return min(candidates, key=len)


def _child_scalars(prefix: str, available: dict[str, dict]) -> list[str]:
    """Rendered scalar children of a declared container key, in file order."""
    full_prefix = _resolve_container_prefix(prefix, available)
    if not full_prefix:
        return []
    return [
        key
        for key in available
        if key.startswith(full_prefix + ".") and not _is_interval_key(key)
    ]


def _own_interval(scalar_key: str, available: dict[str, dict]) -> tuple[str, str]:
    """(lower, upper) recorded for THIS quantity under its own parent path.

    The interval must name the same quantity as the scalar.  A sibling of the
    scalar under the same parent is not enough: results.all_models.ElasticNet
    has both accuracy and auc_ci_lower/upper, and the AUC interval is not the
    accuracy's interval.  Accepted shapes: a bare interval leaf beside the
    scalar ("ci_lower" with "ate") or an interval leaf that extends the
    scalar's leaf ("delta_auc_ci_lower" with "delta_auc").
    """
    parent = _parent(scalar_key)
    if not parent:
        return "", ""
    scalar_words = [
        word for word in _segments(scalar_key) if word and word not in _INTERVAL_WORDS
    ]

    def _same_quantity(key: str) -> bool:
        leaf_words = [
            word for word in _segments(key) if word not in _INTERVAL_WORDS
        ]
        if not leaf_words:
            return True  # a bare ci_lower/lower/upper: the parent quantity's
        return any(
            left.startswith(right) or right.startswith(left)
            for left in leaf_words
            for right in scalar_words
        )

    lower = upper = ""
    for key in available:
        if _parent(key) != parent or not _same_quantity(key):
            continue
        segments = _segments(key)
        if not lower and _matches_any(segments, _INTERVAL_LOWER):
            lower = key
        if not upper and _matches_any(segments, _INTERVAL_UPPER):
            upper = key
    if lower and upper:
        return lower, upper
    return "", ""


def _pick_fallback_key(
    entries: list[dict], declared: list[str], types: tuple[str, ...]
) -> tuple[str, str]:
    """(scalar key, its result type) for the first resolvable primary scalar.

    The fallback never invents a primary result:
    * a declared primary key that resolves to a scalar wins;
    * otherwise the first child of a declared key of an accepted type whose own
      type is also accepted;
    * only a spec that declares NO primary analysis falls back to the run's
      rendered keys by type (the legacy behaviour);
    * anything else inserts nothing - a declared primary key that cannot be
      resolved is a failed analysis, not a licence to report another quantity.
    """
    available = _entry_map(entries)
    for candidate in declared:
        exact = _resolve_exact(candidate, available)
        if exact and not _is_interval_key(exact):
            result_type = classify_result_key(exact) or classify_result_key(candidate)
            if result_type == "fit" and not is_real_fit_statistic(exact):
                # A "fit"-classified key whose leaf is a sample size / count /
                # df: never the abstract's fit index (see is_real_fit_statistic).
                continue
            if result_type == "dif" and not is_real_dif_statistic(exact):
                continue
            if result_type and (not types or result_type in types):
                return exact, result_type
            return exact, ""
    for candidate in declared:
        candidate_type = classify_result_key(candidate)
        if candidate_type not in types:
            continue
        for child in _child_scalars(candidate, available):
            child_type = classify_result_key(child)
            if child_type not in types:
                continue
            if child_type == "fit" and not is_real_fit_statistic(child):
                continue
            if child_type == "dif" and not is_real_dif_statistic(child):
                continue
            return child, child_type
    if declared:
        return "", ""
    for entry in entries:
        key = str(entry["key"])
        if _is_interval_key(key):
            continue
        key_type = classify_result_key(key)
        if key_type not in types:
            continue
        if key_type == "fit" and not is_real_fit_statistic(key):
            continue
        if key_type == "dif" and not is_real_dif_statistic(key):
            continue
        return key, key_type
    return "", ""


#: Batch 35: where the analysis engine computed the estimates, the analysis
#: sample is the engine's population, the one batch 34 shows the writing
#: agents. Dev round 107's self-efficacy abstract printed it (11,469) and the
#: fallback then added the data stage's count (data_report.analytic_n, 11,473).
ENGINE_POPULATION_KEY = "results.engine.population.n"


def _is_sample_key(key: str) -> bool:
    segments = _segments(key)
    if not segments:
        return False
    leaf = segments[-1]
    return leaf in ("n", "n_total", "n_analytic", "sample_size", "analytic_n") or leaf.endswith("_n")


def _sample_key(entries: list[dict]) -> str:
    """The run's own analysis-sample key: the engine's population when the
    engine computed the estimates, else the first data_report count."""
    if any(str(entry["key"]) == ENGINE_POPULATION_KEY for entry in entries):
        return ENGINE_POPULATION_KEY
    rooted = [entry for entry in entries if str(entry["key"]).startswith("data_report.")]
    for entry in rooted + entries:
        if _is_sample_key(str(entry["key"])):
            return str(entry["key"])
    return ""


#: The last dotted part of a key that counts the analysed sample (or a stage
#: of it). Read on the dotted part itself: _segments also splits on
#: underscores, so _is_sample_key only ever sees "n" (the batch's review,
#: finding 3).
_SAMPLE_SIZE_LEAVES = frozenset({
    "n", "n_total", "n_analytic", "analytic_n", "n_after_trim", "n_analysed",
    "n_analyzed", "n_input", "sample_size",
})
#: A key under one group, bin or member counts that part, not the sample: a
#: dataset variable's name (X1SEX), a numeric index (a bin), or a subgroup
#: container. An estimator's id (M1 to M10) is not a variable.
_VARIABLE_SEGMENT = re.compile(r"^(?!M\d{1,2}$)[A-Z][A-Z0-9]*\d[A-Z0-9]*$")


def _is_sample_size_key(key: str) -> bool:
    """Does this key count the analysed sample (not one subgroup, bin or item)?

    A count directly under a dataset variable (``P5_dif.X1SEX.n``) is the
    whole analysis by that variable and counts; one under a level of it
    (``...X1RACE.Hispanic.n``) is a group's and does not (second look,
    finding 4)."""
    parts = [part for part in str(key or "").split(".") if part]
    if len(parts) < 2 or parts[-1].lower() not in _SAMPLE_SIZE_LEAVES:
        return False
    middle = parts[1:-1]
    for index, part in enumerate(middle):
        if part.isdigit() or "subgroup" in part.lower():
            return False
        if _VARIABLE_SEGMENT.match(part) and index < len(middle) - 1:
            return False
    return True


def _abstract_states_sample(abstract_tex: str) -> bool:
    """Does the abstract already cite the analysed sample's size through a key?

    Then the fallback adds none: a second sample sentence either repeats the
    first or, as in round 107 (11,469 printed, 11,473 added), sets a second
    count beside it; an engine run whose abstract cites the data stage's
    count (round 105: 15,518) would get the engine's (15,514) beside it. A
    sample size left unstated is no flaw; two are. A subgroup's or a bin's
    count is not the sample's and does not count; a count typed by hand is
    not seen (none of the 64 recorded step-08 abstracts has one)."""
    return any(_is_sample_size_key(key) for key in abstract_val_keys(abstract_tex))


#: Invariance ladder levels a recorded decision may name (phase-1i round-3).
_INVARIANCE_LEVELS = frozenset({"configural", "metric", "scalar"})


def _invariance_decision_sentence(output_dir: str) -> str:
    """A true sentence from the recorded invariance ladder, or "".

    Used only when the abstract's declared primary type is "fit" but the run
    recorded no real fit statistic (round-2 psy_hsls: the invariance record
    carried group_counts sizes, not fit indices). A decision sentence is
    emitted only when every recorded invariance grouping shares one certified
    level, so it cannot average or pick one group's verdict.
    """
    import json

    path = os.path.join(output_dir or "", "results.json")
    try:
        with open(path, encoding="utf-8") as handle:
            results = json.load(handle)
    except (OSError, ValueError):
        return ""
    measurement = results.get("measurement_results") if isinstance(results, dict) else None
    if not isinstance(measurement, dict):
        return ""
    levels: set[str] = set()
    found = False
    for name, block in measurement.items():
        if not str(name).lower().endswith("invariance") or not isinstance(block, dict):
            continue
        for _group, payload in block.items():
            if not isinstance(payload, dict):
                continue
            level = payload.get("highest_level_held")
            if not isinstance(level, str):
                continue
            found = True
            text = level.strip().lower()
            if text:
                levels.add(text)
    if found and len(levels) == 1:
        (level,) = levels
        if level in _INVARIANCE_LEVELS:
            return "The highest invariance level held in the recorded ladder was " + level + "."
    return ""


def _sample_size_sentence(entries: list[dict]) -> str:
    """The recorded analysis-sample sentence, or "" when no sample key exists."""
    sample_key = _sample_key(entries)
    if not sample_key:
        return ""
    return "The analysis sample is \\val{" + sample_key + "}."


def _sentence_for(key: str, result_type: str, lower: str, upper: str) -> str:
    val = lambda token: "\\val{" + token + "}"
    if result_type == "reliability":
        return "The marginal reliability of the primary scale is " + val(key) + "."
    if result_type == "information":
        return "The test information at the reported point is " + val(key) + "."
    if result_type == "loadings":
        return "The standardized loading for the reported item is " + val(key) + "."
    if result_type == "dif":
        return (
            "The differential item functioning effect size (McFadden pseudo-R-squared change) "
            "for the reported item is " + val(key) + "."
        )
    if result_type == "fit":
        return "The model fit index is " + val(key) + "."
    if lower and upper:
        return (
            "The primary estimate is "
            + val(key)
            + " (95\\% CI ["
            + val(lower)
            + ", "
            + val(upper)
            + "])."
        )
    return "The primary estimate is " + val(key) + "."


def ensure_abstract_primary_result(
    tex: str,
    output_dir: str,
    log: Any | None = None,
) -> tuple[str, dict]:
    """Section 2.3 / I34: never delete the primary-result sentence.

    If the Writer's abstract states no primary result of the declared type,
    insert ONE deterministic sentence from the run's own numbers keys.  The
    interval comes from the selected key's own parent path or not at all; an
    interval recorded for a different quantity is never borrowed.  If no
    resolvable scalar primary key exists, nothing is inserted and the check
    battery reports abstract_missing_primary_result (fail-closed).
    """
    record: dict[str, Any] = {
        "inserted": False,
        "reason": "",
        "sentence": "",
        "key": {},
        "type": "",
        "interval_borrowed": False,
    }
    span = abstract_span(tex)
    if span is None:
        record["reason"] = "no abstract environment or command"
        return tex, record
    spec = _read_spec(output_dir)
    state = abstract_primary_state(tex, spec)
    if state["satisfied"]:
        record["reason"] = "the abstract already states the declared primary result"
        record["key"] = {"matched": state["matched_keys"]}
        return tex, record
    entries = _numbers_entries(output_dir)
    declared = _declared_keys(spec)
    types = primary_result_types(spec)
    available = _entry_map(entries)
    estimate = lower = upper = ""
    estimate_type = ""
    if state["primary_ok"]:
        # The abstract states the primary key but the effect has no interval.
        # The sentence inserted below states that key with its OWN interval or
        # with none; an interval recorded for another quantity is never used.
        # The fact still fires when no own interval exists (the fallback cannot
        # invent one), but the abstract now states the primary estimate.
        estimate = state["matched_keys"][0]
        estimate_type = classify_result_key(estimate) or ""
        if not available_map_has(available, estimate):
            estimate = ""
        else:
            lower, upper = _own_interval(estimate, available)
    if not estimate:
        estimate, estimate_type = _pick_fallback_key(entries, declared, types)
        if estimate and estimate_type == "fit" and not is_real_fit_statistic(estimate):
            # Defense in depth: the fit-index sentence may never bind a count.
            estimate = ""
        if not estimate and "fit" in types:
            # Phase-1i round-3: a declared fit primary with no recorded fit
            # statistic gets the invariance decision (or the analysis sample)
            # sentence - never a group_counts/n/count scalar dressed up as a
            # "model fit index".
            alternative = _invariance_decision_sentence(output_dir)
            alternative_type = "fit_decision"
            if not alternative:
                if _abstract_states_sample(tex[span[0]: span[1]]):
                    # Batch 35: the abstract already states the sample; a
                    # second sample sentence would only repeat it or set a
                    # second count beside it (the batch's review, finding 4).
                    record["reason"] = (
                        "the declared primary type is fit, no real fit "
                        "statistic or invariance decision is recorded, and the "
                        "abstract already states the sample: nothing inserted"
                    )
                    record["sample_already_stated"] = True
                    return tex, record
                alternative = _sample_size_sentence(entries)
                alternative_type = "sample_size"
            if alternative:
                body = tex[span[0]: span[1]]
                new_body = body.rstrip() + "\n\n" + alternative + "\n"
                tex = tex[: span[0]] + new_body + tex[span[1]:]
                sample_key = _sample_key(entries)
                record.update({
                    "inserted": True,
                    "reason": (
                        "the declared primary type is fit but no real fit "
                        "statistic is recorded; the recorded invariance "
                        "decision / analysis sample was stated instead"
                    ),
                    "sentence": alternative,
                    "type": alternative_type,
                    "key": {
                        "estimate": "",
                        "interval_lower": "",
                        "interval_upper": "",
                        "sample": sample_key,
                        "interval_own": False,
                    },
                    "interval_borrowed": False,
                })
                if log is not None:
                    try:
                        log(
                            "Finalize (b3): abstract fit-index fallback avoided "
                            "a non-fit count; invariance decision/sample "
                            "sentence inserted instead"
                        )
                    except Exception:  # noqa: BLE001, S110 - logging never fails
                        pass
                return tex, record
        if not estimate:
            record["reason"] = (
                "no resolvable scalar primary key exists in numbers.tex; the "
                "abstract fallback cannot be built"
            )
            return tex, record
        lower, upper = _own_interval(estimate, available)
        if estimate_type == "effect" and not (lower and upper):
            # An effect with no interval of its own: state the estimate only.
            lower = upper = ""
    sample_key = _sample_key(entries)
    sample_stated = bool(sample_key) and _abstract_states_sample(tex[span[0]: span[1]])
    if sample_stated:
        sample_key = ""
    sentence = _sentence_for(estimate, estimate_type, lower, upper)
    if sample_key:
        sentence += " The analysis sample is \\val{" + sample_key + "}."
    body = tex[span[0]: span[1]]
    new_body = body.rstrip() + "\n\n" + sentence + "\n"
    tex = tex[: span[0]] + new_body + tex[span[1]:]
    record.update(
        {
            "inserted": True,
            "reason": "the abstract states no primary result of the declared type; a deterministic keys sentence was inserted",
            "sentence": sentence,
            "type": estimate_type,
            "key": {
                "estimate": estimate,
                "interval_lower": lower,
                "interval_upper": upper,
                "sample": sample_key,
                "interval_own": bool(lower and upper),
            },
            "interval_borrowed": False,
            "sample_already_stated": sample_stated,
        }
    )
    if log is not None:
        try:
            log(
                "Finalize (b3): abstract primary-result sentence inserted "
                "deterministically from the declared primary key type"
            )
        except Exception:  # noqa: BLE001, S110 - logging never fails the fallback
            pass
    return tex, record


def available_map_has(available: dict[str, dict], key: str) -> bool:
    return bool(_resolve_exact(key, available))


def _read_spec(output_dir: str) -> dict:
    import json

    path = os.path.join(output_dir or "", "research_spec.json")
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}
