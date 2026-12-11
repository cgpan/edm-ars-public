"""Phase 1j WP3: the typed fact sheet and the role check.

Every number a manuscript may print is a key of the run's \\val list
(src/numbers.inventory): an artifact path such as
results.estimates.M2.point_estimate or data_report.class_balance.class_1. Before
1j a key carried a value, a print format and a reader label, but not WHAT the
number is or WHOM it describes, so the Writer could bind any key in any
sentence. ho_cau r1's abstract bound data_report.class_balance.class_1 (.76,
the whole analytic sample's college-attendance rate) as "of the treated", while
its own body said about 97% of the treated attend; six batch sentences bound an
observed statistic as a conventional threshold.

This module builds, by code and from the artifact paths alone, one fact per
key:

- value, rendered text and unit (count, proportion, percent, score, fit index,
  p value);
- role: estimate, se, interval_bound, threshold, n, rate, difference, fit, p
  or other;
- population: analytic sample, treated, control, train, test or a named group;
- reader label.

The role check reads the manuscript sentence by sentence. A \\val bound next
to role or population words ("of the treated", "threshold", "difference",
"interval") must agree with the fact it binds; a sentence that does not is a
finding the Writer must answer (the sentence goes back to the Writer).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from src import numbers as numbers_mod

ROLE_ESTIMATE = "estimate"
ROLE_SE = "se"
ROLE_INTERVAL = "interval_bound"
ROLE_THRESHOLD = "threshold"
ROLE_N = "n"
ROLE_RATE = "rate"
ROLE_DIFFERENCE = "difference"
ROLE_FIT = "fit"
ROLE_P = "p"
ROLE_OTHER = "other"

POP_ANALYTIC = "analytic_sample"
POP_TREATED = "treated"
POP_CONTROL = "control"
POP_TRAIN = "train"
POP_TEST = "test"

_SEGMENT = r"(?:^|[._])"
_END = r"(?:[._]|$)"


def _has(pattern: str, key: str) -> bool:
    return bool(re.search(_SEGMENT + "(?:" + pattern + ")" + _END, key, re.IGNORECASE))


#: Phase 1j batch 47: the two threshold blocks of a prediction run. Their
#: paths hold "threshold", so every numeric leaf used to get the role
#: threshold: round 110's Writer was shown Youden's J (decision_threshold.value)
#: as a threshold and printed it as "a fixed 0.45 cutoff". Only the threshold
#: leaf is a threshold; the others get roles by what they are.
_THRESHOLD_BLOCKS = (
    ("results", "decision_threshold"),
    ("results", "probability_calibration", "threshold"),
)
_THRESHOLD_BLOCK_N = frozenset({"n", "n_train"})
_THRESHOLD_BLOCK_RATES = frozenset(
    {
        "positive_rate",
        "train_base_rate",
        "flag_rate_train",
        "test_flag_rate",
        "capacity",
        "sensitivity",
        "specificity",
        "precision",
    }
)


def _threshold_block_role(lowered: str, kind: str) -> Optional[str]:
    """The role of a leaf of a threshold block, or None for any other key."""
    segments = lowered.split(".")
    rest: list[str] = []
    for block in _THRESHOLD_BLOCKS:
        if tuple(segments[: len(block)]) == block and len(segments) > len(block):
            rest = segments[len(block):]
            break
    if not rest:
        return None
    leaf = rest[0]
    if leaf == "threshold" and len(rest) == 1:
        return ROLE_THRESHOLD
    if leaf in _THRESHOLD_BLOCK_RATES:
        return ROLE_RATE
    if leaf in _THRESHOLD_BLOCK_N and len(rest) == 1:
        return ROLE_N
    if leaf in ("value", "positive_label"):
        return ROLE_OTHER
    if kind == numbers_mod.COUNT:
        return ROLE_N
    if kind == numbers_mod.PERCENT or _has(r"rate|rates|share|proportion|prop|[a-z0-9_]*_rate", leaf):
        return ROLE_RATE
    return ROLE_OTHER


def fact_role(key: str, kind: str) -> str:
    """What the number is, from its artifact path and its print class."""
    lowered = key.lower()
    leaf = lowered.rsplit(".", 1)[-1]
    parent = lowered.rsplit(".", 2)[-2] if lowered.count(".") >= 1 else ""
    block_role = _threshold_block_role(lowered, kind)
    if block_role is not None:
        return block_role
    if _has(r"thresholds?|cutoffs?|cut_offs?|caliper|fit_rules?|rules?|criteri(?:on|a)|bands?|conventions?", lowered):
        return ROLE_THRESHOLD
    if (
        _has(r"ci_lower|ci_upper|ci_low|ci_high|lower|upper|[a-z0-9_]*_ci_lower|[a-z0-9_]*_ci_upper", leaf)
        or (re.search(r"(?:^|_)ci(?:_[a-z]+)?$", parent) and leaf in {"0", "1"})
    ):
        return ROLE_INTERVAL
    if kind == numbers_mod.P_VALUE:
        return ROLE_P
    if kind == numbers_mod.FIT and not _has(r"delta_[a-z]+|delta", leaf):
        return ROLE_FIT
    if _has(r"se|std_error|standard_error|[a-z0-9_]*_se|bootstrap_se|robust_se|cluster_se", leaf):
        return ROLE_SE
    if _has(r"delta|diff|difference|[a-z0-9_]*_diff|smd|std_diff|gap|change|contrast|delta_[a-z0-9]+", lowered.rsplit(".", 2)[-1] + "." + leaf if "." in lowered else leaf):
        return ROLE_DIFFERENCE
    if kind == numbers_mod.COUNT:
        return ROLE_N
    if (
        kind == numbers_mod.PERCENT
        or lowered.startswith("data_report.class_balance.")
        or _has(r"rate|rates|prevalence|proportion|prop|share|outcome_mean|[a-z0-9_]*_rate", lowered)
    ):
        return ROLE_RATE
    if lowered.startswith("results."):
        return ROLE_ESTIMATE
    return ROLE_OTHER


def fact_population(key: str) -> str:
    """Whom the number describes, from its artifact path."""
    lowered = key.lower()
    # The fix trial (2026-11-15): the positivity guard's n_discarded_* keys
    # count treated students (its ATT rule discards treated students only),
    # also where the name holds "control" for the support they fell outside
    # (n_discarded_outside_control_support, n_discarded_above_max_control).
    # The role check read "control" from those two names and would flag a
    # true sentence about treated students.
    if lowered.rsplit(".", 1)[-1].startswith("n_discarded_") and (
        ".positivity_guard." in lowered or ".positivity_diagnostics." in lowered
    ):
        return POP_TREATED
    if _has(r"treated|treatment|n_treated|treated_n|[a-z0-9_]*_treated", lowered):
        return POP_TREATED
    if _has(r"control|controls|comparison|untreated|n_control|control_n|[a-z0-9_]*_control", lowered):
        return POP_CONTROL
    if _has(r"train|n_train|training", lowered):
        return POP_TRAIN
    if _has(r"test|n_test|holdout|held_out", lowered):
        return POP_TEST
    match = re.search(r"(?:^|\.)(?:groups|subgroups?|subgroup_performance|by_group)\.([^.]+(?:\.[^.]+)?)", key)
    if match:
        return "group:" + match.group(1)
    return POP_ANALYTIC


def fact_unit(kind: str) -> str:
    return {
        numbers_mod.COUNT: "count",
        numbers_mod.PERCENT: "percent",
        numbers_mod.BOUNDED: "proportion_or_bounded",
        numbers_mod.FIT: "fit_index",
        numbers_mod.P_VALUE: "p_value",
    }.get(kind, "score")


@dataclass(frozen=True)
class Fact:
    id: str
    value: float
    rendered: str
    unit: str
    role: str
    population: str
    label: str
    source: str


def build_fact_sheet(results: Optional[dict], data_report: Optional[dict]) -> list[Fact]:
    """One typed fact per \\val key the run can report (same keys as numbers.tex)."""
    facts: list[Fact] = []
    for entry in numbers_mod.inventory(results or {}, data_report or {}):
        facts.append(
            Fact(
                id=entry.key,
                value=float(entry.value),
                rendered=str(entry.rendered),
                unit=fact_unit(entry.kind),
                role=fact_role(entry.source, entry.kind),
                population=fact_population(entry.source),
                label=str(entry.label or ""),
                source=entry.source,
            )
        )
    return facts


def write_fact_sheet(output_dir: str | Path, facts: list[Fact]) -> Path:
    path = Path(output_dir) / "fact_sheet.json"
    payload = {
        "schema": "phase1j-fact-sheet/1",
        "n_facts": len(facts),
        "facts": [asdict(fact) for fact in facts],
    }
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


#: The field that keeps what a key's path alone gives as its population.
POPULATION_FROM_PATH = "population_from_path"


def fact_sheet_populations_from_key_table(
    output_dir: str | Path, describes: Optional[dict[str, str]]
) -> int:
    """Make fact_sheet.json say what the Writer's key table says a key describes.

    The fix trial (2026-11-14, after run 12). ``describes`` is the key table's
    own map of key to "describes" words where the key's path alone misleads
    (src.fact_position.describes_overrides: the extract, a split, the data
    report's sample). The file's reader is the falsifier, and the file said
    "analytic_sample" for such a key while the Writer was told another sample:
    dev round 101's x1mtheff_itr wrote, truly, "The training split carries an
    outcome rate of .75", and the falsifier answered that the balance "belongs
    to the analytic sample".

    The call SETS the file's populations: for a key in the map, the map's
    words; for every other key, the word its path gives. Every fact gets the
    field population_from_path with that word, as its last field, so that all
    facts keep one list of fields (the falsifier's request writes the field
    names once when they do). n_population_from_key_table is the number of
    facts whose population is not the path's word; it is written, zero
    included, and returned. Calling it again with the same map changes
    nothing. The facts in memory, which the role check and the fixed
    sentences read, are not touched. A file that is missing or is not the
    fact sheet is left alone (0).
    """
    path = Path(output_dir) / "fact_sheet.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    rows = payload.get("facts") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return 0
    from_key_table = 0
    for row in rows:
        from_path = row.pop(POPULATION_FROM_PATH, row.get("population"))
        words = str((describes or {}).get(str(row.get("id"))) or "").strip()
        row["population"] = words or from_path
        row[POPULATION_FROM_PATH] = from_path
        from_key_table += row["population"] != from_path
    payload["n_population_from_key_table"] = from_key_table
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return from_key_table


def key_table_populations(output_dir: str | Path, values: Optional[dict[str, Any]] = None) -> dict[str, str]:
    """{key: words} for the facts whose population fact_sheet.json holds from the key table.

    What fact_sheet_populations_from_key_table wrote, read back from the
    file: the facts whose population is not the word their path gives. Empty
    for a file that is missing, is not the fact sheet or was never aligned.

    With ``values`` ({key: value} of the facts about to be written), only a
    key whose value in the file is that same value is returned: the words
    were said of a number, and they are not carried over to another one (a
    report on disk that differs from the one the Writer held, a file left by
    another run).
    """
    path = Path(output_dir) / "fact_sheet.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    rows = payload.get("facts") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return {}
    kept: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict) or POPULATION_FROM_PATH not in row:
            continue
        key = str(row.get("id"))
        words = str(row.get("population") or "").strip()
        if not words or words == row.get(POPULATION_FROM_PATH):
            continue
        if values is not None and not (key in values and values[key] == row.get("value")):
            continue
        kept[key] = words
    return kept


# ---------------------------------------------------------------------------
# The role check
# ---------------------------------------------------------------------------

_VAL = re.compile(r"\\val\{([^{}]+)\}")

#: Population words bound to a number: "<n> of the treated", "among the
#: treated", "treated students" right after it, "of the comparison group".
_TREATED_AFTER = re.compile(
    r"^\s*(?:\\%|%|percent)?\s*(?:of|among|for|in)\s+(?:the\s+)?(?:treated|treatment)\b", re.IGNORECASE
)
_CONTROL_AFTER = re.compile(
    r"^\s*(?:\\%|%|percent)?\s*(?:of|among|for|in)\s+(?:the\s+)?(?:control|comparison|untreated)\b", re.IGNORECASE
)
_TREATED_BEFORE = re.compile(
    r"\b(?:among|of|for|in)\s+(?:the\s+)?treated(?:\s+(?:students|group|units|arm))?\s*,?\s*(?:about\s+|roughly\s+)?$",
    re.IGNORECASE,
)
_CONTROL_BEFORE = re.compile(
    r"\b(?:among|of|for|in)\s+(?:the\s+)?(?:control|comparison|untreated)(?:\s+(?:students|group|units|arm))?\s*,?\s*(?:about\s+|roughly\s+)?$",
    re.IGNORECASE,
)
#: Only "CI" / "confidence interval": a bare "interval" also names trimming
#: windows ("outside the interval from .05 to .95"), whose endpoints are
#: thresholds -- three false positives on the 1i batch replay.
_INTERVAL_BEFORE = re.compile(
    r"(?:confidence\s+interval|\bCI)\s*(?:of|=|:|is|from|spanning)?\s*\[?\s*$", re.IGNORECASE
)
_DIFFERENCE_BEFORE = re.compile(
    r"(?:\bdiffer(?:s|ed)?\s+by|\ba\s+difference\s+of|\bthe\s+difference\s+(?:was|is|of)|\ba\s+gap\s+of)\s*$",
    re.IGNORECASE,
)
_THRESHOLD_BEFORE = re.compile(r"(?:threshold|cutoff|cut-off|criterion|caliper)\s+(?:of|for|is|=|:|at|was)\s*$", re.IGNORECASE)
_THRESHOLD_AFTER = re.compile(r"^\s*(?:[a-z][a-z-]*\s+)?(?:threshold|cutoff|cut-off|criterion)\b", re.IGNORECASE)
_OBSERVED_AT_CRITERION_BEFORE = re.compile(
    r"\b(?:failed|passed|missed|cleared|met|violated|satisfied|exceeded)\s+"
    r"(?:the\s+|its\s+)?(?:[A-Za-z0-9_-]+\s+){0,6}(?:criterion|threshold|cut-?off)\s+at\s*$",
    re.IGNORECASE,
)


def _sentences(tex: str) -> list[tuple[int, int]]:
    from src.citations import sentence_spans

    return sentence_spans(tex)


#: What a threshold is a threshold OF, from its path. A matching caliper is not
#: a balance threshold (ho_cau r3 bound results.estimates.M2.caliper_used as "the
#: conventional ... threshold" for the post-matching SMD).
def threshold_of(key: str) -> str:
    lowered = key.lower()
    if "caliper" in lowered:
        return "matching_caliper"
    match = re.search(r"fit_rules?\.(?:thresholds\.)?([a-z_]+)", lowered)
    if match:
        return "fit:" + match.group(1)
    inv_match = re.search(
        r"(?:invariance_rule|p6_invariance(?:_numeric_sensitivity)?\.[^.]+\.rule)\.(?:thresholds\.)?([a-z_]+)",
        lowered,
    )
    if inv_match:
        leaf = inv_match.group(1)
        if "cfi" in leaf:
            return "fit:cfi"
        if "rmsea" in leaf:
            return "fit:rmsea"
        if "srmr" in leaf:
            return "fit:srmr"
        if "tli" in leaf:
            return "fit:tli"
    if re.search(r"smd|balance|imbalance", lowered):
        return "balance"
    if re.search(r"dif|delta_r2|pseudo_r2|mcfadden", lowered):
        return "dif"
    return "other"


#: Words that say which statistic a threshold sentence is about.
_SUBJECT_WORDS = (
    ("balance", re.compile(r"\b(?:SMD|standardi[sz]ed mean difference|balance|imbalance)\b", re.IGNORECASE)),
    ("fit:cfi", re.compile(r"\b(?:CFI|comparative fit)\b")),
    ("fit:tli", re.compile(r"\b(?:TLI|Tucker)\b")),
    ("fit:rmsea", re.compile(r"\bRMSEA\b")),
    ("fit:srmr", re.compile(r"\bSRMR\b")),
)
#: Batch 66 (O3(a), generated runs only): the spelled-out names of the two
#: residual indices, so a clause "the standardized root mean square residual was
#: val{srmr}, below the val{thresholds.srmr} threshold" says fit:srmr itself
#: instead of falling back to the sentence's earlier CFI/TLI clause.
_SUBJECT_WORDS_SPELLED = (
    ("fit:rmsea", re.compile(r"\broot\s+mean\s+square\s+error\s+of\s+approximation\b", re.IGNORECASE)),
    ("fit:srmr", re.compile(r"\bstandardi[sz]ed\s+root\s+mean\s+square\s+residual\b", re.IGNORECASE)),
)


def _subject_words() -> tuple[tuple[str, re.Pattern[str]], ...]:
    from src import registry_resolver

    if registry_resolver.active() is None:
        return _SUBJECT_WORDS
    return _SUBJECT_WORDS + _SUBJECT_WORDS_SPELLED


def record_findings(tex: str, facts: list[Fact]) -> list[dict[str, Any]]:
    """Threshold records that equal the statistic they judge (a recording error).

    psy_interest r1 recorded fit_rule.cfi = .994, the model's observed CFI, so
    "above the .994 threshold the rule sets" was true of the record and false
    of the rule. A threshold fact that equals the observed fact it judges, and
    is bound in the manuscript, is reported.
    """
    by_id = {fact.id: fact for fact in facts}
    bound = {match.group(1).strip() for match in _VAL.finditer(tex or "")}
    findings: list[dict[str, Any]] = []
    for fact in facts:
        if fact.role != ROLE_THRESHOLD or fact.id not in bound:
            continue
        match = re.search(r"^(.*)\.fit_rules?\.(?:thresholds\.)?([A-Za-z_]+)$", fact.id)
        if not match:
            continue
        observed = by_id.get(match.group(1) + ".fit." + match.group(2))
        if observed is not None and observed.rendered == fact.rendered:
            findings.append(
                {
                    "code": "fact_record_threshold_equals_observed",
                    "key": fact.id,
                    "message": (
                        fact.id + " (" + fact.rendered + ") equals the observed " + observed.id
                        + ": the threshold record holds the statistic, not the rule"
                    ),
                    "offset": (tex or "").find("\\val{" + fact.id + "}"),
                    "snippet": fact.id + " = " + fact.rendered + " = " + observed.id,
                }
            )
    return findings


_TABLE_PROMISE = re.compile(
    r"Table~?\\ref\{(tab:[^{}]+)\}[^.]{0,200}?\b(?:reports?|shows?|lists?|gives?|presents?|summari[sz]es?)\b([^.]{0,200})\.",
)
_RATE_WORDS = re.compile(r"\b(?:outcome\s+)?(?:rates?|percentages?|proportions?|prevalence|shares?)\b", re.IGNORECASE)
_RATE_COLUMN = re.compile(r"rate|%|percent|proportion|prevalence|share|mean", re.IGNORECASE)


def display_promise_findings(tex: str, output_dir: str | Path | None) -> list[dict[str, Any]]:
    """A sentence promises a rate column the referenced code-built table lacks.

    x1mtheff_itr r1, ho_itr r1 and r3 wrote "Table 1 reports the analytic
    sample, the training and evaluation splits, and the outcome rate"; the
    table record (tables/itr_tab1_sample.json) has the columns Sample and n.
    """
    if output_dir is None:
        return []
    findings: list[dict[str, Any]] = []
    for match in _TABLE_PROMISE.finditer(tex or ""):
        if not _RATE_WORDS.search(match.group(2)):
            continue
        label = match.group(1).split(":", 1)[-1]
        record_path = Path(output_dir) / "tables" / (label + ".json")
        if not record_path.is_file():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        header = " ".join(str(cell) for cell in record.get("header") or [])
        row_labels = " ".join(
            str((row[0] or {}).get("text", "")) if isinstance(row, list) and row and isinstance(row[0], dict) else ""
            for row in record.get("rows") or []
        )
        if _RATE_COLUMN.search(header) or _RATE_COLUMN.search(row_labels):
            continue
        findings.append(
            {
                "code": "display_promise_absent",
                "key": match.group(1),
                "message": (
                    "the sentence says " + match.group(1) + " reports a rate; the table's columns are "
                    + repr(record.get("header"))
                ),
                "offset": match.start(),
                "snippet": " ".join(match.group(0).split())[:240],
            }
        )
    return findings


def role_findings(tex: str, facts: list[Fact], *, output_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Sentences whose role or population words disagree with the bound fact."""
    by_id = {fact.id: fact for fact in facts}
    findings: list[dict[str, Any]] = list(display_promise_findings(tex, output_dir))
    text = tex or ""
    masked_text = re.sub(
        r"\\(?:val|label|[A-Za-z]*ref|[A-Za-z]*cite[A-Za-z]*)\{[^{}]*\}",
        lambda m: "x" * len(m.group(0)),
        text,
    )
    masked_text = re.sub(r"\.(?=\d)", "d", masked_text)
    for match in _VAL.finditer(text):
        fact = by_id.get(match.group(1).strip())
        if fact is None:
            continue
        before = text[max(0, match.start() - 80): match.start()]
        after = text[match.end(): match.end() + 60]
        claimed_population = None
        if _TREATED_AFTER.search(after) or _TREATED_BEFORE.search(before):
            claimed_population = POP_TREATED
        elif _CONTROL_AFTER.search(after) or _CONTROL_BEFORE.search(before):
            claimed_population = POP_CONTROL
        snippet = " ".join(text[max(0, match.start() - 140): match.end() + 100].split())
        if claimed_population and fact.population != claimed_population:
            findings.append(
                {
                    "code": "fact_population_mismatch",
                    "key": fact.id,
                    "claimed": claimed_population,
                    "fact_population": fact.population,
                    "message": (
                        "the sentence says the number describes the " + claimed_population
                        + " group, but " + fact.id + " (" + (fact.label or fact.source) + ") describes the "
                        + fact.population.replace("_", " ")
                    ),
                    "offset": match.start(),
                    "snippet": snippet,
                }
            )
        # An interval bound: "CI [x, y]", "interval of x to y", "95% CI x-y".
        if _INTERVAL_BEFORE.search(before[-48:]) and fact.role not in (ROLE_INTERVAL,):
            findings.append(
                {
                    "code": "fact_role_mismatch",
                    "key": fact.id,
                    "claimed": ROLE_INTERVAL,
                    "fact_role": fact.role,
                    "message": (
                        "the sentence binds " + fact.id + " (" + (fact.label or fact.source) + ", a "
                        + fact.role + ") as an interval bound"
                    ),
                    "offset": match.start(),
                    "snippet": snippet,
                }
            )
        # A difference: "differ(ed) by x", "a difference of x", "a gap of x".
        # Effect estimates (ATT, ATE, coefficients) are differences; rates,
        # counts, fit indices, p values and SEs are not.
        if _DIFFERENCE_BEFORE.search(before[-40:]) and fact.role in (ROLE_RATE, ROLE_N, ROLE_FIT, ROLE_P, ROLE_SE):
            findings.append(
                {
                    "code": "fact_role_mismatch",
                    "key": fact.id,
                    "claimed": ROLE_DIFFERENCE,
                    "fact_role": fact.role,
                    "message": (
                        "the sentence binds " + fact.id + " (" + (fact.label or fact.source) + ", a "
                        + fact.role + ") as a difference"
                    ),
                    "offset": match.start(),
                    "snippet": snippet,
                }
            )
        observed_at_criterion = bool(
            _OBSERVED_AT_CRITERION_BEFORE.search(before)
            and not _THRESHOLD_AFTER.search(after)
            and fact.role in (ROLE_FIT, ROLE_ESTIMATE, ROLE_P, ROLE_RATE)
        )
        if not observed_at_criterion and (
            _THRESHOLD_BEFORE.search(before[-40:]) or _THRESHOLD_AFTER.search(after)
        ):
            wrong_kind = ""
            if fact.role != ROLE_THRESHOLD:
                wrong_kind = "a " + fact.role
            else:
                # The sentence's own subject says which threshold it means.
                # Batch 64 (B64-7 / S3): mask \val{...} dots before finding
                # sentence/clause boundaries, match the local clause first, and
                # fall back to sentence_said when the local clause is anaphoric.
                punct_before = max(
                    masked_text.rfind(".", 0, match.start()),
                    masked_text.rfind("!", 0, match.start()),
                    masked_text.rfind("?", 0, match.start()),
                )
                para_before = masked_text.rfind("\n\n", 0, match.start())
                sentence_start = max(
                    0 if punct_before < 0 else punct_before + 1,
                    0 if para_before < 0 else para_before + 2,
                )
                punct_after_m = re.search(r"[.!?]", masked_text[match.end():])
                dot_after = (
                    match.end() + punct_after_m.start()
                    if punct_after_m is not None
                    else -1
                )
                para_after = masked_text.find("\n\n", match.end())
                candidates_end = [
                    pos for pos in (dot_after, para_after) if pos >= 0
                ]
                sentence_end = (
                    min(min(candidates_end) + 1, match.end() + 200)
                    if candidates_end
                    else min(len(masked_text), match.end() + 120)
                )
                full_sentence = masked_text[sentence_start:sentence_end]
                subject_words = _subject_words()
                sentence_said = list(
                    dict.fromkeys(
                        name for name, pattern in subject_words if pattern.search(full_sentence)
                    )
                )
                rel_pos = match.start() - sentence_start
                clause_breaks = [0]
                for brk in re.finditer(
                    r"[;:]|,\s+(?:and|but|while|whereas)\b",
                    full_sentence,
                    re.IGNORECASE,
                ):
                    clause_breaks.append(brk.start())
                clause_breaks.append(len(full_sentence))
                local_clause = full_sentence
                for b_idx in range(len(clause_breaks) - 1):
                    if clause_breaks[b_idx] <= rel_pos < clause_breaks[b_idx + 1]:
                        local_clause = full_sentence[
                            clause_breaks[b_idx]:clause_breaks[b_idx + 1]
                        ]
                        break
                local_said = list(
                    dict.fromkeys(
                        name for name, pattern in subject_words if pattern.search(local_clause)
                    )
                )
                said = local_said if local_said else sentence_said
                kind = threshold_of(fact.id)
                if said and kind != "other" and kind not in said:
                    wrong_kind = "the " + kind.replace("_", " ") + " threshold, not a " + "/".join(said) + " threshold"
            if wrong_kind:
                findings.append(
                    {
                        "code": "fact_role_mismatch",
                        "key": fact.id,
                        "claimed": ROLE_THRESHOLD,
                        "fact_role": fact.role,
                        "message": (
                            "the sentence binds " + fact.id + " (" + (fact.label or fact.source) + ", "
                            + wrong_kind + ") as a threshold"
                        ),
                        "offset": match.start(),
                        "snippet": snippet,
                    }
                )
    return findings


# ---------------------------------------------------------------------------
# Code-written sentences
# ---------------------------------------------------------------------------
#
# The sentence families that went wrong in 1i are written by code from the
# fact sheet, with \val bindings only to facts whose role and population the
# sentence states: the sample flow, the fit rules, the outcome rate and the
# estimator comparison. The Writer receives them as fixed sentences. A family
# whose facts are missing gets no sentence (never a guessed one).


def facts_from_entries(entries: list) -> list[Fact]:
    """Typed facts for the exact entries a run's numbers.tex was rendered from."""
    return [
        Fact(
            id=entry.key,
            value=float(entry.value),
            rendered=str(entry.rendered),
            unit=fact_unit(entry.kind),
            role=fact_role(entry.source, entry.kind),
            population=fact_population(entry.source),
            label=str(entry.label or ""),
            source=entry.source,
        )
        for entry in entries
    ]


def _val(key: str) -> str:
    return "\\val{" + key + "}"


def _stage_holds_the_analytic_n(stage: Any) -> bool:
    """True when the flow record filled the outcome stage with data_report.analytic_n."""
    source = stage.get("source") if isinstance(stage, dict) else None
    return isinstance(source, str) and source.startswith("data_report.analytic_n")


def sample_flow_sentence(
    results: dict, facts: dict[str, Fact], notes: Optional[dict] = None
) -> Optional[str]:
    stages = ((results or {}).get("participant_flow") or {}).get("stages") or {}
    base = "results.participant_flow.stages."
    extract = base + "extract.n"
    outcome = base + "outcome_observed.n"
    if extract not in facts:
        return None
    parts = ["Of the " + _val(extract) + " students in the extract"]
    # Phase 1j batch 32: the key of the count each printed clause ends with,
    # so that the split clause can stand after the clause whose count it
    # divides (see below).
    counts = [extract]
    if (stages.get("outcome_observed") or {}).get("applicable") and outcome in facts:
        # The fix trial (2026-11-11, class B: the wording of a sentence code
        # writes). When no outcome count is recorded the flow record puts the
        # Data Engineer's analytic n in this stage and says so in its source.
        # That n can also leave out rows dropped for a missing treatment, so
        # "had an observed outcome" understated the count (x1mtheff_itr, round
        # 94: 13,925 printed, 17,335 observed). The sentence then says only
        # what the record knows: the number is what data preparation kept,
        # and data preparation excludes a missing outcome. It claims nothing
        # about other exclusions, which a later stage may make. No number
        # changes.
        if _stage_holds_the_analytic_n(stages.get("outcome_observed")):
            parts[0] += (
                ", " + _val(outcome) + " remained after data preparation, which excludes "
                "students with a missing outcome"
            )
        else:
            parts[0] += ", " + _val(outcome) + " had an observed outcome"
        counts[0] = outcome
    # Batch 30: where the host counted who has a treatment value, the
    # sentence says how many of the students with an outcome are analysed and
    # why the others are not, each number by its own key.
    treatment = stages.get("treatment_observed") or {}
    treated_n = base + "treatment_observed.n"
    if (
        treatment.get("applicable")
        and str(treatment.get("source") or "").startswith("the host's count")
        and treated_n in facts
        and "had an observed outcome" in parts[0]
    ):
        clause = _val(treated_n) + " of them had a value of the treatment variable"
        left_out = base + "treatment_observed.dropped"
        reasons = [
            (base + "treatment_observed.dropped_by_reason." + str(index) + ".n", str(item.get("reason") or ""))
            for index, item in enumerate(treatment.get("dropped_by_reason") or [])
            if isinstance(item, dict)
        ]
        if left_out in facts and facts[left_out].value > 0:
            clause += "; the other " + _val(left_out) + " had none"
            if reasons and all(key in facts and words for key, words in reasons):
                clause += " (" + "; ".join(_val(key) + ": " + words for key, words in reasons) + ")"
        parts.append(clause)
        counts.append(treated_n)
        # A complete-case sample: students with a treatment value who were
        # then left out for a covariate with no value are said too, so that
        # the sentence never calls a student analysed who was not.
        covariates = stages.get("covariates_complete") or {}
        complete_n = base + "covariates_complete.n"
        complete_dropped = base + "covariates_complete.dropped"
        if (
            covariates.get("applicable")
            and complete_n in facts
            and complete_dropped in facts
            and facts[complete_dropped].value > 0
        ):
            parts.append(
                _val(complete_n) + " remained after " + _val(complete_dropped)
                + " students with a covariate that has no value were left out"
            )
            counts.append(complete_n)
    trimmed = stages.get("trimmed") or {}
    trimmed_at = None
    if trimmed.get("applicable") and (base + "trimmed.n") in facts:
        trimmed_at = len(parts)
        parts.append(
            _val(base + "trimmed.n") + " remained after students outside the propensity-score overlap region were trimmed"
        )
        counts.append(base + "trimmed.n")
    split = stages.get("split") or {}
    train_key, test_key = base + "split.train", base + "split.test"
    if split.get("applicable") and train_key in facts and test_key in facts:
        # Phase 1j batch 32 (class B: the words of a sentence the Writer is
        # given). The clause stood last whatever it divided: in 23 of the 35
        # recorded Phase 1j sentences with a trimmed clause, the split (drawn
        # before trimming) followed a trimmed count it does not sum to. It
        # now stands after the clause whose count it divides, with one move
        # only: after the last printed clause when it sums to that count;
        # else before the trimmed clause when it sums to the count of the
        # clause printed just before it, the trimmed clause then saying "of
        # them"; else it is left out, because it would state an arithmetic
        # that does not hold. The placement goes to ``notes`` (written into
        # code_sentences.json by the Writer), never into the sentences the
        # Writer is shown.
        clause = (
            "the sample was split into " + _val(train_key) + " training and "
            + _val(test_key) + " test students"
        )
        def _number(key: str) -> Optional[float]:
            value = getattr(facts.get(key), "value", None)
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        train_n, test_n = _number(train_key), _number(test_key)
        total = None if train_n is None or test_n is None else train_n + test_n

        def _same(key: str) -> bool:
            number = _number(key)
            return total is not None and number is not None and abs(number - total) < 1e-9

        if total is None:
            # Facts that carry no value (a caller that gives keys only): the
            # clause stands last, as before this batch.
            parts.append(clause)
            placement = "after the last printed clause (the counts were not given)"
        elif _same(counts[-1]):
            parts.append(clause)
            placement = "after the last printed clause, whose count it sums to"
        elif trimmed_at is not None and trimmed_at >= 1 and _same(counts[trimmed_at - 1]):
            parts.insert(trimmed_at, clause)
            parts[trimmed_at + 1] = (
                _val(base + "trimmed.n")
                + " of them remained after students outside the propensity-score overlap region were trimmed"
            )
            placement = "before the trimmed clause: it sums to the count of the clause printed just before that"
        else:
            placement = (
                "left out: training plus test is " + format(total, "g")
                + ", the count of no printed clause it could follow"
            )
        if notes is not None:
            notes["sample_flow_split"] = placement
    if len(parts) == 1 and outcome not in parts[0]:
        return None
    return "; ".join(parts) + "."


_FIT_DIRECTION = {"cfi": "at least", "tli": "at least", "rmsea": "at most", "srmr": "at most"}
_FIT_NAME = {"cfi": "the CFI", "tli": "the TLI", "rmsea": "the RMSEA", "srmr": "the SRMR"}


def fit_rule_sentence(facts: dict[str, Fact]) -> Optional[str]:
    """Adequate fit stated from the rule's thresholds -- never from a record
    that holds the observed statistic (fact_record_threshold_equals_observed)."""
    rules: dict[str, dict[str, str]] = {}
    for fact in facts.values():
        match = re.search(r"^(.*)\.fit_rules?\.(cfi|tli|rmsea|srmr)$", fact.id)
        if not match:
            continue
        observed = facts.get(match.group(1) + ".fit." + match.group(2))
        if observed is not None and observed.rendered == fact.rendered:
            continue  # a recording error: no sentence binds it
        rules.setdefault(match.group(1), {})[match.group(2)] = fact.id
    if not rules:
        return None
    model, keys = sorted(rules.items(), key=lambda item: -len(item[1]))[0]
    clauses = [
        _FIT_NAME[index] + " was " + _FIT_DIRECTION[index] + " " + _val(keys[index])
        for index in ("cfi", "tli", "rmsea", "srmr")
        if index in keys
    ]
    if len(clauses) == 1:
        body = clauses[0]
    else:
        body = ", ".join(clauses[:-1]) + " and " + clauses[-1]
    return "Fit was judged adequate when " + body + "."


def outcome_rate_sentence(facts: dict[str, Fact], outcome_label: str = "") -> Optional[str]:
    key = "data_report.class_balance.class_1"
    if key not in facts or not outcome_label.strip():
        return None  # no guessed wording: without the outcome's label, no sentence
    what = outcome_label.strip().rstrip(".")
    return (
        "In the analytic sample the outcome rate (" + what + ") was " + _val(key)
        + "; this rate describes the whole analytic sample, not either treatment group."
    )


def estimator_comparison_sentence(results: dict, facts: dict[str, Fact]) -> Optional[str]:
    from src.reader_labels import estimator_label

    estimates = (results or {}).get("estimates") or {}
    points = []
    for name, record in estimates.items():
        key = "results.estimates." + str(name) + ".point_estimate"
        if key in facts and isinstance(record, dict):
            points.append((facts[key].value, key, estimator_label(name, record.get("method_name"))))
    if len(points) < 2:
        return None
    points.sort()
    low, high = points[0], points[-1]
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    return (
        "Across the " + words.get(len(points), str(len(points))) + " estimators the point estimate ranged from "
        + _val(low[1]) + " (" + low[2] + ") to " + _val(high[1]) + " (" + high[2] + ")."
    )


def code_sentences(
    results: dict,
    data_report: dict,
    entries: list,
    outcome_label: str = "",
    notes: Optional[dict] = None,
) -> dict[str, str]:
    """The fixed sentences for one run, keyed by family; families without facts are absent."""
    facts = {fact.id: fact for fact in facts_from_entries(entries)}
    out: dict[str, str] = {}
    # The fix trial (2026-11-13). The outcome-rate sentence says "In the
    # analytic sample ... this rate describes the whole analytic sample" of
    # the data report's class balance. When the analysis records another
    # analytic n than the data report's, that is false of the analysis's
    # sample, and the sentence is not written (src/fact_position.py).
    # The fix trial (2026-11-14): nor when the balance's own arithmetic shows
    # it to be the training or the test split's rate (in 11 of the 30 recorded
    # 1j runs with a balance): "the whole analytic sample" is then false of it.
    from src.fact_position import BALANCE_SPLIT_WORDS, balance_sample, report_sample_gap

    rate_sentence = (
        None
        if report_sample_gap(results, data_report) is not None
        or balance_sample(data_report) in BALANCE_SPLIT_WORDS
        else outcome_rate_sentence(facts, outcome_label)
    )
    for family, sentence in (
        ("sample_flow", sample_flow_sentence(results, facts, notes)),
        ("fit_rules", fit_rule_sentence(facts)),
        ("outcome_rate", rate_sentence),
        ("estimator_comparison", estimator_comparison_sentence(results, facts)),
    ):
        if sentence:
            out[family] = sentence
    return out


def code_sentences_block(sentences: dict[str, str]) -> str:
    """Prompt block for the Writer: fixed sentences, verbatim."""
    if not sentences:
        return ""
    lines = [
        "## Fixed sentences (written by code from the fact sheet)",
        "When the manuscript states one of these facts, use the sentence below verbatim",
        "(you may place it in any section and add sentences around it). Do not restate",
        "these facts in other words, and do not bind their keys in any other role.",
        "",
    ]
    for family, sentence in sentences.items():
        lines.append("- " + family + ": " + sentence)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The release producer (verification.finalize.page_checks: fact_roles)
# ---------------------------------------------------------------------------

FACT_ROLE_MISMATCH = "fact_role_mismatch"


def collect_fact_role_findings(
    output_dir: Optional[str] = None,
    *,
    config: Optional[dict] = None,
    tex: Optional[str] = None,
    results: Optional[dict] = None,
    spec: Optional[dict] = None,
    write_sheet: bool = True,
    **_: Any,
) -> list[dict[str, Any]]:
    """Page-check producer for the released manuscript (finalize final battery).

    One observed fact, fact_role_mismatch, with the variant in ``kind``:
    population (a sample rate bound "of the treated"), role (an observed
    statistic bound as a threshold, a non-interval as a CI bound, a rate or
    count as a difference), record (a threshold record that equals the
    statistic it judges) and display (a sentence promising a column the
    code-built table lacks). Recorded and reported; it blocks only once the
    owner's measurement rule is met (WP8 mutation evidence).
    """
    del config
    if not output_dir:
        return []
    root = Path(output_dir)
    text = tex if tex is not None else ((root / "paper.tex").read_text(encoding="utf-8") if (root / "paper.tex").is_file() else "")
    if not text:
        return []
    if results is None:
        path = root / "results.json"
        results = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    report_path = root / "data_report.json"
    data_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    required = numbers_mod.primary_result_keys(spec or {})
    facts = facts_from_entries(numbers_mod.inventory(results or {}, data_report, required_keys=required))
    if write_sheet:
        # During a run only: a replay over recorded cells passes
        # write_sheet=False (records are never edited after their run).
        #
        # The fix trial (2026-11-15): this rewrite comes after the Writer's
        # and put the path's population back for every key, so the falsifier
        # never read what the Writer's key table had said. What the file
        # holds from the key table is read first and applied again, for the
        # keys whose value is still the value those words were said of.
        try:
            kept = key_table_populations(root, values={fact.id: fact.value for fact in facts})
        except Exception:  # noqa: BLE001 - the file is rewritten as before
            kept = None
        write_fact_sheet(root, facts)
        if kept is not None:
            try:
                fact_sheet_populations_from_key_table(root, kept)
            except Exception:  # noqa: BLE001 - the file as rewritten still stands
                pass
    found = role_findings(text, facts, output_dir=root) + record_findings(text, facts)
    return [
        {
            "code": FACT_ROLE_MISMATCH,
            "kind": item["code"],
            "severity": "error",
            "message": item["message"],
            "where": "paper.tex offset " + str(item.get("offset")),
            "snippet": item.get("snippet", ""),
            "key": item.get("key", ""),
        }
        for item in found
    ]
