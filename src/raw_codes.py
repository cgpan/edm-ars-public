"""Raw variable-code sets derived from an active generated run registry (Phase 1j batch 58 / J8).

Host-only single source of truth (never copied into the sandbox). While a run
with its own registry (``gen_...``) is active via :mod:`src.registry_resolver`,
this module exposes the code-shaped survey variable names and item-bank codes
declared by that registry so manuscript, figure, table, rewrite-contract,
prose-battery, and candidate-selection checks see non-NCES variable codes
(PISA ``ST004D01T`` / ``ESCS`` / ``PV1MATH``, TIMSS ``ASBG01`` / ``BSBM19A`` /
``BSMMAT01`` / ``IDSCHOOL``, etc.).

When no run registry is active (every hand-written dataset: HSLS:09, ELS:2002,
the panel, ASSISTments), :func:`active_code_set` returns ``None`` immediately
with zero I/O so hand-written runs keep every byte and every check decision.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from src import registry_resolver

#: Standard statistical, methodological, and survey acronyms that may appear
#: legitimately in reader-facing APA prose, tables, and figures.
SAFE_PROSE_ACRONYMS: frozenset[str] = frozenset(
    {
        "ACT",
        "AERA",
        "AIPW",
        "ANOVA",
        "ATC",
        "ATE",
        "ATT",
        "ATU",
        "AUC",
        "AUPRC",
        "AUROC",
        "CATE",
        "CFA",
        "CFI",
        "COVID",
        "CTT",
        "DAG",
        "DID",
        "DIF",
        "FDR",
        "GED",
        "GLM",
        "GPA",
        "GRM",
        "HSLS",
        "ICC",
        "IEA",
        "IPW",
        "IRT",
        "ISCED",
        "ITR",
        "LATE",
        "NAEP",
        "NCES",
        "OECD",
        "OLS",
        "PCA",
        "PISA",
        "PSM",
        "RMSE",
        "RMSEA",
        "ROC",
        "SAT",
        "SES",
        "SHAP",
        "SMD",
        "SRMR",
        "STEM",
        "TIMSS",
        "TLI",
        "TMLE",
        "USA",
        "VIF",
        "WLS",
        "WLSMV",
    }
)

_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{1,63}")
_CAMEL_TRANSITION_RE = re.compile(r"[a-z][A-Z]")
_ITEM_STEM_PATTERNS: tuple[re.Pattern[str], ...] = (
    # TIMSS-like trailing item letter: BSBM19A -> BSBM19
    re.compile(r"^([A-Z]+[0-9]+)[A-Z]$"),
    # PISA-like item suffix: ST290Q01WA -> ST290Q01 and ST290
    re.compile(r"^([A-Z]+[0-9]+[A-Z][0-9]+)[A-Z]{1,2}$"),
    re.compile(r"^([A-Z]+[0-9]+)Q[0-9]+[A-Z]{0,2}$"),
)


def is_code_shaped(name: Any) -> bool:
    """True when *name* looks like a dataset variable/item code, not plain prose.

    Prevents false positives on ordinary lowercase English column names
    (``age``, ``score``, ``grade``, ``region``, ``passed``) and standard
    research acronyms (:data:`SAFE_PROSE_ACRONYMS`).
    """
    if not isinstance(name, str):
        return False
    if not _IDENTIFIER_RE.fullmatch(name):
        return False
    if name in SAFE_PROSE_ACRONYMS:
        return False
    if "_" in name:
        return True
    has_digit = any(ch.isdigit() for ch in name)
    has_alpha = any(ch.isalpha() for ch in name)
    if len(name) >= 3 and has_digit and has_alpha:
        return True
    if len(name) >= 3 and name.isalpha() and name.isupper():
        return True
    if _CAMEL_TRANSITION_RE.search(name):
        return True
    return False


def _item_family_stems(item_codes: Iterable[str]) -> frozenset[str]:
    stems: set[str] = set()
    for code in item_codes:
        for pattern in _ITEM_STEM_PATTERNS:
            match = pattern.fullmatch(code)
            if match:
                stem = match.group(1)
                if is_code_shaped(stem):
                    stems.add(stem)
    return frozenset(stems)


def _add_str(target: set[str], value: Any) -> None:
    if isinstance(value, str) and value.strip():
        target.add(value.strip())


def _add_str_list(target: set[str], value: Any) -> None:
    if isinstance(value, list):
        for item in value:
            _add_str(target, item)


def _add_design_var(target: set[str], value: Any) -> None:
    if isinstance(value, str):
        _add_str(target, value)
    elif isinstance(value, Mapping):
        for key in ("id_variable", "variable", "name"):
            _add_str(target, value.get(key))


def declared_names_from_registry(
    registry: Mapping[str, Any],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Extract ``(all_declared_names, survey_codes, item_codes)`` from *registry*.

    * ``all_declared_names`` holds every non-empty variable name declared under
      ``variables`` (unfiltered).
    * ``survey_codes`` and ``item_codes`` hold the code-shaped names (filtered
      by :func:`is_code_shaped`). Includes ``subset.variable`` (e.g. PISA
      ``CNT``), ``derived_variables`` and ``source_columns``, and
      ``survey_design`` identifiers/strata/psu/cluster/weights. When a name
      appears in both ``item_banks`` and ``variables``, ``item_codes`` wins so
      item wording is always required.
    """
    all_declared: set[str] = set()
    raw_survey: set[str] = set()
    raw_items: set[str] = set()

    for entry in registry_resolver.variable_entries(registry):
        for key in ("name", "variable"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                tok = val.strip()
                all_declared.add(tok)
                raw_survey.add(tok)
        _add_str(raw_survey, entry.get("source_variable"))
        _add_str_list(raw_survey, entry.get("source_columns"))

    subset = registry.get("subset")
    if isinstance(subset, Mapping):
        _add_str(raw_survey, subset.get("variable"))

    derived = registry.get("derived_variables")
    if isinstance(derived, Mapping):
        for dname, dspec in derived.items():
            _add_str(raw_survey, dname)
            if isinstance(dspec, Mapping):
                _add_str(raw_survey, dspec.get("name"))
                _add_str(raw_survey, dspec.get("source_variable"))
                _add_str_list(raw_survey, dspec.get("source_columns"))
    elif isinstance(derived, list):
        for dspec in derived:
            if isinstance(dspec, Mapping):
                _add_str(raw_survey, dspec.get("name"))
                _add_str(raw_survey, dspec.get("source_variable"))
                _add_str_list(raw_survey, dspec.get("source_columns"))

    design = registry.get("survey_design")
    if isinstance(design, Mapping):
        for key in ("id_variable", "student_id"):
            _add_str(raw_survey, design.get(key))
        for key in ("cluster", "strata", "stratum", "psu"):
            _add_design_var(raw_survey, design.get(key))
        weights = design.get("weights")
        if isinstance(weights, Mapping):
            _add_str(raw_survey, weights.get("primary_weight"))
            _add_str_list(raw_survey, weights.get("variables"))
        _add_str(raw_survey, design.get("documented_primary_weight"))
        _add_str_list(raw_survey, design.get("documented_weights"))
        rep_weights = design.get("replicate_weights")
        if isinstance(rep_weights, Mapping):
            _add_str_list(raw_survey, rep_weights.get("variables"))
        doc_rep = design.get("documented_replicate_design")
        if isinstance(doc_rep, Mapping):
            _add_str(raw_survey, doc_rep.get("zone_variable"))
            _add_str(raw_survey, doc_rep.get("replicate_code_variable"))
            _add_str_list(raw_survey, doc_rep.get("variables"))

    tier3_rules = registry.get("tier3_exclusion_rules")
    if isinstance(tier3_rules, Mapping):
        _add_str_list(raw_survey, tier3_rules.get("exact_matches"))

    item_banks = registry.get("item_banks")
    if isinstance(item_banks, Mapping):
        for bank in item_banks.values():
            if not isinstance(bank, Mapping):
                continue
            _add_str_list(raw_items, bank.get("items"))
            item_labels = bank.get("item_labels")
            if isinstance(item_labels, Mapping):
                for code in item_labels:
                    _add_str(raw_items, code)

    item_codes = frozenset(name for name in raw_items if is_code_shaped(name))
    survey_codes = frozenset(
        name for name in raw_survey if is_code_shaped(name) and name not in item_codes
    )
    return frozenset(all_declared), survey_codes, item_codes


def _alternation(names: Iterable[str]) -> str:
    ordered = sorted({n for n in names if n}, key=lambda s: (-len(s), s))
    return "|".join(re.escape(n) for n in ordered)


_WRAPPED_TABLE_INTERLEAVE = (
    r"(?:\s+(?:"
    r"(?-i:[A-Z][A-Z0-9_]{1,19})"
    r"|(?-i:[A-Z][a-z]{2,24}(?:-[A-Za-z]{2,24})*)(?:[ \t]+(?-i:of|in|to|for|on|at|by|and|with)\b)?"
    r"|[<>≤≥]?[-+\u2212]?(?:\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+\.\d+|\.\d+|\d+)%?,?;?\*{0,3}"
    r"|(?:\u2014|\u2013|---|--)"
    r"|(?i:yes|no|pass|fail|none|negligible|moderate|large)"
    r")){1,10}"
)


def _normalize_item_phrase(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    text = (
        raw.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u2010", "-")
        .replace("\u2013", "-")
    )
    text = re.sub(r"\s+", " ", text).strip(" \t\r\n.;:,?!")
    lowered = text.lower()
    if len(lowered) < 16 or len(lowered.split()) < 4:
        return None
    return lowered


def item_phrases_from_registry(
    registry: Mapping[str, Any],
    item_codes: frozenset[str],
) -> tuple[str, ...]:
    """Normalized multi-word respondent item stems declared by *registry*."""
    phrases: set[str] = set()
    item_banks = registry.get("item_banks")
    if isinstance(item_banks, Mapping):
        for bank in item_banks.values():
            if not isinstance(bank, Mapping):
                continue
            item_labels = bank.get("item_labels")
            if isinstance(item_labels, Mapping):
                for raw_label in item_labels.values():
                    norm = _normalize_item_phrase(raw_label)
                    if norm:
                        phrases.add(norm)
    for entry in registry_resolver.variable_entries(registry):
        code = entry.get("name") or entry.get("variable")
        if isinstance(code, str) and code.strip() in item_codes:
            norm = _normalize_item_phrase(entry.get("label"))
            if norm:
                phrases.add(norm)
    return tuple(sorted(phrases, key=lambda s: (-len(s), s)))


def _compile_item_wrapped_pattern(
    phrases: Iterable[str],
) -> Optional[re.Pattern[str]]:
    """Match active item stems split across wrapped PDF table columns."""
    parts: list[str] = []
    for phrase in phrases:
        words = phrase.split()
        n_words = len(words)
        if n_words < 5:
            continue
        splits = list(range(2, n_words - 1))
        if n_words - 1 >= 4 and len(words[-1]) >= 4:
            splits.append(n_words - 1)
        lead = (
            r"(?<![A-Za-z0-9_])"
            if (words[0][:1].isalnum() or words[0][:1] == "_")
            else ""
        )
        tail = (
            r"(?![A-Za-z0-9_])"
            if (words[-1][-1:].isalnum() or words[-1][-1:] == "_")
            else ""
        )
        escaped_words = [
            re.escape(w).replace(r"\-", r"(?:-|\u2010|\u2013)") for w in words
        ]
        for k in splits:
            left = r"\s+".join(escaped_words[:k])
            full_right = r"\s+".join(escaped_words[k:]) + tail
            two_split_alts: list[str] = []
            if n_words - k >= 4:
                second_splits = list(range(k + 2, n_words - 1))
                if n_words - 1 - k >= 2 and len(words[-1]) >= 4:
                    second_splits.append(n_words - 1)
                for k2 in second_splits:
                    mid = r"\s+".join(escaped_words[k:k2])
                    rem = r"\s+".join(escaped_words[k2:]) + tail
                    two_split_alts.append(
                        mid + _WRAPPED_TABLE_INTERLEAVE + r"\s+" + rem
                    )
            if two_split_alts:
                parts.append(
                    lead
                    + left
                    + _WRAPPED_TABLE_INTERLEAVE
                    + r"\s+(?:"
                    + full_right
                    + "|"
                    + "|".join(two_split_alts)
                    + r")"
                )
            else:
                parts.append(
                    lead + left + _WRAPPED_TABLE_INTERLEAVE + r"\s+" + full_right
                )
    if not parts:
        return None
    return re.compile("|".join(parts), re.IGNORECASE)


@dataclass(frozen=True)
class ActiveRawCodes:
    """Compiled raw-code detectors for one active generated run registry."""

    sha256: str
    all_declared_names: frozenset[str]
    survey_codes: frozenset[str]
    item_codes: frozenset[str]
    all_codes: frozenset[str]
    survey_pattern: Optional[re.Pattern[str]]
    item_pattern: Optional[re.Pattern[str]]
    all_pattern: Optional[re.Pattern[str]]
    encoded_pattern: Optional[re.Pattern[str]]
    all_or_encoded_pattern: Optional[re.Pattern[str]]
    respelled_prefix_pattern: Optional[re.Pattern[str]]
    leading_prefix_pattern: Optional[re.Pattern[str]]
    battery_pattern: Optional[re.Pattern[str]]
    item_phrases: tuple[str, ...] = ()
    item_wrapped_pattern: Optional[re.Pattern[str]] = None


def build_code_set(registry: Mapping[str, Any], sha256: str = "") -> ActiveRawCodes:
    """Compile an :class:`ActiveRawCodes` bundle from a parsed registry mapping."""
    all_declared, survey_codes, item_codes = declared_names_from_registry(registry)
    all_codes = survey_codes | item_codes
    item_phrases = item_phrases_from_registry(registry, item_codes)

    survey_alt = _alternation(survey_codes)
    item_alt = _alternation(item_codes)
    all_alt = _alternation(all_codes)
    battery_tokens = item_codes | _item_family_stems(item_codes)
    battery_alt = _alternation(battery_tokens)

    return ActiveRawCodes(
        sha256=sha256,
        all_declared_names=all_declared,
        survey_codes=survey_codes,
        item_codes=item_codes,
        all_codes=all_codes,
        survey_pattern=(
            re.compile(r"(?<![A-Za-z0-9_])(" + survey_alt + r")(?![A-Za-z0-9_])")
            if survey_alt
            else None
        ),
        item_pattern=(
            re.compile(r"(?<![A-Za-z0-9_])(" + item_alt + r")(?![A-Za-z0-9_])")
            if item_alt
            else None
        ),
        all_pattern=(
            re.compile(r"(?<![A-Za-z0-9_])(" + all_alt + r")(?![A-Za-z0-9_])")
            if all_alt
            else None
        ),
        encoded_pattern=(
            re.compile(
                r"(?<![A-Za-z0-9_])((?:" + all_alt + r")_[A-Za-z0-9_]+)(?![A-Za-z0-9_])"
            )
            if all_alt
            else None
        ),
        all_or_encoded_pattern=(
            re.compile(
                r"(?<![A-Za-z0-9_])((?:"
                + all_alt
                + r")(?:_[A-Za-z0-9_]+)?)(?![A-Za-z0-9_])"
            )
            if all_alt
            else None
        ),
        respelled_prefix_pattern=(
            re.compile(
                r"(?<![A-Za-z0-9_])(?:" + all_alt + r")\s+(?=[A-Z][a-z])"
            )
            if all_alt
            else None
        ),
        leading_prefix_pattern=(
            re.compile(r"^(?:" + all_alt + r")\s+") if all_alt else None
        ),
        battery_pattern=(
            re.compile(
                r"(?<![A-Za-z0-9_])(?:" + battery_alt + r")(?![A-Za-z0-9_])"
            )
            if battery_alt
            else None
        ),
        item_phrases=item_phrases,
        item_wrapped_pattern=_compile_item_wrapped_pattern(item_phrases),
    )


_ACTIVE_CACHE: dict[str, ActiveRawCodes] = {}


def clear_cache() -> None:
    """Clear the sha256-keyed compiled-pattern cache."""
    _ACTIVE_CACHE.clear()


def active_code_set() -> Optional[ActiveRawCodes]:
    """Compiled raw-code detectors for the active generated run registry, or None.

    Returns ``None`` immediately when no run registry is active (every
    hand-written run). Propagates :class:`src.registry_resolver.RunRegistryError`
    loudly if the active registry fails to parse.
    """
    current = registry_resolver.active()
    if current is None:
        return None
    cached = _ACTIVE_CACHE.get(current.sha256)
    if cached is not None:
        return cached
    built = build_code_set(current.content(), sha256=current.sha256)
    _ACTIVE_CACHE[current.sha256] = built
    return built


def search_active_code(text: Any) -> Optional[re.Match[str]]:
    """Search *text* for any active generated-registry code (or encoded dummy)."""
    codes = active_code_set()
    if codes is None or codes.all_or_encoded_pattern is None:
        return None
    return codes.all_or_encoded_pattern.search(str(text or ""))


def is_active_code(token: Any) -> bool:
    """True when *token* is an active generated-registry code or encoded dummy."""
    codes = active_code_set()
    if codes is None or codes.all_or_encoded_pattern is None:
        return False
    value = str(token or "").strip()
    if not value:
        return False
    if value in codes.all_codes:
        return True
    return codes.all_or_encoded_pattern.fullmatch(value) is not None
