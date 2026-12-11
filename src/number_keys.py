"""Phase 1j batch 36: which recorded keys a hand-typed number may take.

The number rule (src/finalize.py, _apply_prose_decimal_rule) used to send a
sentence with an unsupported decimal to the Writer with every number locked,
so the Writer could only return it unchanged, and the host then deleted it
(153 sentences in 45 of 60 recorded runs; round 107's "First ... Third").
The reviewed redesign (docs/number_rule_design.md and its review of
2026-11-17): the host marks each unsupported number, offers the keys that
print its value and that the sentence names, the Writer picks one by letter
or none, and the host writes the key. This module is the host's part of the
choice: no model, no I/O.

A key is OFFERED for a typed number only when all of these hold:
- its value equals the typed number at the typed precision (sign included);
- it is not a count (a typed decimal is never offered a count key);
- it is not superseded in an engine run (batch 34: the agents never see it);
- its path holds no numeric index and no dataset-variable segment: a grid or
  list member, or one group's figure, says by its name only that it belongs
  to some member, not which;
- the number's role agrees with the key's: a key whose path marks a rule
  (threshold, rule, cutoff, criterion, bound, floor, limit, trim, alpha,
  caliper) only when the words beside the number make it a rule ("at or
  above .95", "the .06 threshold"), and any other key only when they do not;
- the sentence names it: every distinctive word of the key's name stands in
  the sentence before the number or within WINDOW_AFTER words after it, as a
  word, a hyphen-joined word ("E-value" for e_value), or the initials of
  consecutive words ("comparative fit index" for cfi); container words
  (results, estimates, value, threshold, ...) do not count;
- of the keys so named, only those whose name stands nearest the number.
Validated on the recorded sentences before it is used (reviews/n30/).

Phase 1j batch 40: a number whose role is "rule" is no longer marked for the
Writer; it is kept as typed. named_rule_keys() and rule_number_verdict()
record how it stands against the record: verified by an offered key,
differing from a rule key the sentence names, or unverified (the record
names no such rule).

Phase 1j batch 52.1 & batch 73: the role test reads the forms the recorded
rule numbers it read as observed need, and only those (number_role).
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Iterable, Mapping, Optional

#: Words that name a container or a role, never a statistic.
GENERIC = frozenset({
    "results", "result", "data", "report", "estimates", "estimate", "value", "values",
    "measurement", "numbers", "summary", "meta", "stats", "statistic", "statistics",
    "threshold", "thresholds", "rule", "rules", "level", "bound", "bounds", "limit",
    "cutoff", "criterion", "floor", "ceiling", "n", "count", "total", "overall", "all",
    "models", "model", "fit", "the", "of", "and", "at", "by", "in", "on", "for",
    # Phase 1j batch 43: "used" names no statistic (caliper_used,
    # threshold_used); round 109's caliper sentence never says it.
    "used",
})
#: Phase 1j batch 43: the long forms of the abbreviations found in key
#: names. Round 109's "the maximum control weight is 12.29" was never offered
#: results.estimates.M3.max_weight, whose word is "max". The list is closed;
#: a word is never matched by a prefix ("min" is not "minutes"), and a new
#: form is a change of the rule, written down first.
WORD_FORMS = {
    "max": ("maximum", "maximal"),
    "min": ("minimum", "minimal"),
    "avg": ("average",),
    "pct": ("percent", "percentage"),
    "prop": ("proportion",),
    "std": ("standard", "standardized", "standardised"),
    "diff": ("difference",),
    "corr": ("correlation",),
    "coef": ("coefficient",),
    "num": ("number",),
}
#: Phase 1j batch 43 (its review, finding 1): the statistics any estimator
#: can report. A member's key for one of these is never offered unless the
#: sentence names that member, even when no other member has the key: in the
#: treatment-rule runs only M1 holds se, att and ci_lower, and "For the
#: policy tree, the bootstrap SE of the value gain is 0.01" must not be
#: offered M1's se.
ESTIMATE_STATISTICS = frozenset({
    "point_estimate", "estimate", "att", "ate", "atc", "se", "ci_lower", "ci_upper", "p_value",
})
_STOP = frozenset({"of", "the", "and", "on", "for", "to", "in", "a", "an", "at", "by", "with"})
_MODEL_ID = re.compile(r"^m\d{1,2}$")
_NUMERIC = re.compile(r"^-?\d+(?:\.\d+)?$")
#: A dataset variable's name (X1SEX, X1RACE, BYSEX, F1SES1) or a group level
#: below it (Asian-non-Hispanic, Male); estimator ids (M1 to M10) are not.
_VARIABLE = re.compile(r"^(?!M\d{1,2}$)[A-Z][A-Z0-9]{3,}$")
_LEVEL = re.compile(r"^(?:.*[A-Z].*-.*|[A-Z][a-z]+)$")
_RULE_SEGMENT = re.compile(
    r"(threshold|rule|cutoff|criterion|criteria|bound|floor|limit|trim|alpha|caliper)", re.I
)
_RULE_BEFORE = re.compile(
    r"(at or above|at or below|at least|at most|no greater than|no more than|no less than|"
    # Phase 1j batch 46: "exceeded" too (round 108's 0.95 stop in the past
    # tense: "whose estimated propensity exceeded 0.95").
    r"no smaller than|does not exceed|not exceed|exceed(?:s|ed)?|above|below|under|over|"
    r"threshold of|cutoff of|criterion of|floor of|ceiling of|bound of|reach(?:es)?|"
    r"of at least|"
    # Phase 1j batch 42 (round 109's design look): comparisons in words and
    # signs, and the settings a rule is applied at ("trimmed at 0.95",
    # "caliper of 0.2"), which read as observed values and were still sent.
    r"less than|greater than|more than|fewer than|lower than|higher than|smaller than|"
    r"larger than|trimmed at|trimming at|truncated at|capped at|cut off at|caliper of|"
    # Phase 1j batch 43: the interval a setting confines a quantity to
    # (round 109: "the propensity clipped to the interval from 0.01 to 0.99",
    # reworded to "a bounded interval" although the record holds both bounds).
    # Not "restricted to", which a sample's count follows ("restricted to
    # 2,855 students") as often as a setting.
    r"(?:clipped (?:to|at)|bounded at|winsori[sz]ed at)"
    r"(?: the (?:interval|range))?(?: from| between)?|"
    r"[<>≤≥]=?)\s*$",
    re.I,
)
#: Phase 1j batch 43: the second number of a range ("from 0.01 to 0.99",
#: "between .2 and .8"), whose first number is read on its own.
_RANGE_SECOND = re.compile(r"(?:from|between)\s+([-−]?\d*\.?\d+)\s+(?:to|and)\s*$", re.I)
_RULE_AFTER = re.compile(
    r"^\s*(thresholds?|cut-?offs?|criteria|criterion|floors?|ceilings?|bound|level|rules?|"
    r"or (?:higher|lower|above|below|more|less)|"
    # Batch 42: a number named as a rule after it (".90 as an adequate floor");
    # not "bound", "minimum", "maximum" or "limit", which name results too
    # ("0.94 as the maximum", ".91 as the upper limit": its second look).
    r"as (?:an? |the )?(?:[a-z]+ )?(?:floors?|thresholds?|cut-?offs?|criteria|criterion))\b",
    re.I,
)
_SLASH_RULE_HEAD_AFTER = re.compile(
    r"^(?:/0?\.\d+){1,3}\s*(?:thresholds?|cut-?offs?|criteria|criterion|benchmarks?|rules?)\b",
    re.I,
)
_SLASH_RULE_TAIL_BEFORE = re.compile(r"0?\.\d+(?:/0?\.\d+){0,2}/$")
_SLASH_RULE_TAIL_AFTER = re.compile(
    r"^(?:/0?\.\d+){0,2}\s*(?:thresholds?|cut-?offs?|criteria|criterion|benchmarks?|rules?)\b",
    re.I,
)
#: Phase 1j batch 52.1 (docs/b52_design.md, "After the look") & batch 73:
#: the forms the recorded rule numbers that the test above read as observed
#: need, and only those.
_RULE_BEFORE_B52 = re.compile(
    r"(?:\b(?:the\s+conventional\s+threshold\s+is|threshold\s+is\s+not)\s+"
    r"(?:an\s+absolute\s+value\s+of\s+)?"
    r"|\b(?:fixed|set)\s+at\s+"
    r"|\bconventional\s+"
    r"|\b(?:learning\s+rate|mixing\s+(?:parameter|ratio|weight)"
    r"|(?:regularization\s+|l1\s+|l2\s+)?penalty"
    r"|regularization\s+(?:parameter|strength|weight)"
    r"|shrinkage(?:\s+rate)?|step\s+size"
    r"|subsample(?:\s+(?:rate|ratio|fraction))?"
    r"|colsample(?:_(?:bytree|bylevel|bynode)|\s+by\s+(?:tree|level|node))?"
    r"|min(?:imum)?\s+(?:child\s+weight|impurity\s+decrease))"
    r"\s+(?:of|at|is|was|set\s+(?:to|at)|=)\s+)$",
    re.I,
)
_RULE_AFTER_B52 = re.compile(r"^\s*significance\s+level\b", re.I)
_PAIRED_RULE_BEFORE = re.compile(
    r"\b(?:above|below|under|over|within|outside)\s+(?:an?\s+|the\s+)$",
    re.I,
)
_PAIRED_RULE_AFTER = re.compile(
    r"^\s*(?:balance\s+|flagging\s+|conventional\s+|decision\s+|classification\s+"
    r"|invariance\s+|fit\s+|positivity\s+|overlap\s+|trimming\s+)?"
    r"(?:threshold|cut-?off|criterion|floor|ceiling)\b",
    re.I,
)
_B52_BEFORE_WINDOW = 60
_TYPED = r"[-−]?\d*\.?\d+"
_RANGE_NEXT_TO = re.compile(r"\s+to\s+(" + _TYPED + r")(?!\d)(?!\.\d)")
_RANGE_NEXT_AND = re.compile(r"\s+and\s+(" + _TYPED + r")(?!\d)(?!\.\d)")
_RANGE_BETWEEN_BEFORE = re.compile(r"\bbetween\s+$", re.I)
_RANGE_PREVIOUS_TO = re.compile(r"(?<![\d.])(" + _TYPED + r")\s+to\s+$")
_RANGE_PREVIOUS_AND = re.compile(r"\bbetween\s+(" + _TYPED + r")\s+and\s+$", re.I)
WINDOW_AFTER = 8
MAX_OFFERED = 8


def typed_number(text: str) -> Optional[tuple[float, int]]:
    """(value, decimal places) of a typed number such as ".95" or "-0.00167"."""
    raw = str(text or "").replace("−", "-").replace(",", "").strip()
    try:
        value = float(raw)
    except ValueError:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    places = len(raw.split(".", 1)[1]) if "." in raw else 0
    return value, places


def is_rule_key(key: str) -> bool:
    return any(_RULE_SEGMENT.search(segment) for segment in str(key).split("."))


def number_role(sentence: str, start: int, end: int) -> str:
    """"rule" when the words beside the number make it a rule, else "observed".

    Phase 1j batch 52.1 & batch 73: also when a batch 52.1 form stands beside it,
    when a paired preposition+article+rule-noun surrounds it ("above the 0.10
    balance criterion"), when the same number stood earlier in the sentence with
    the role "rule", or when the other end of a range ("X to Y", "from X to Y",
    "between X and Y") is kept by one of these forms.
    """
    return _number_role(sentence, start, end, frozenset())


def _number_role(sentence: str, start: int, end: int, busy: frozenset) -> str:
    offset = max(0, start - 40)
    before = sentence[offset:start]
    after = sentence[end:end + 25]
    after_slash = sentence[end:end + 40]
    if _RULE_BEFORE.search(before) or _RULE_AFTER.search(after):
        return "rule"
    if _SLASH_RULE_HEAD_AFTER.search(after_slash) or (
        _SLASH_RULE_TAIL_BEFORE.search(before)
        and _SLASH_RULE_TAIL_AFTER.search(after_slash)
    ):
        return "rule"
    # Phase 1j batch 43: a range's second number is a rule when its first is.
    second = _RANGE_SECOND.search(before)
    if second:
        first_start = offset + second.start(1)
        if _RULE_BEFORE.search(sentence[max(0, first_start - 40):first_start]):
            return "rule"
    busy = busy | {(start, end)}
    if _batch52_form(sentence, start, end, busy):
        return "rule"
    other = _range_other_end(sentence, start, end)
    if other is not None and other not in busy:
        if _batch52_form(sentence, other[0], other[1], busy | {other}):
            return "rule"
    return "observed"


def _batch52_form(sentence: str, start: int, end: int, busy: frozenset = frozenset()) -> str:
    """The batch 52.1 / batch 73 form that makes sentence[start:end] a rule."""
    before = sentence[max(0, start - _B52_BEFORE_WINDOW):start]
    found = _RULE_BEFORE_B52.search(before)
    if found:
        return "before: " + " ".join(found.group(0).split())
    found = _RULE_AFTER_B52.search(sentence[end:end + 25])
    if found:
        return "after: " + " ".join(found.group(0).split())
    if _PAIRED_RULE_BEFORE.search(before) and _PAIRED_RULE_AFTER.search(sentence[end:end + 40]):
        return "paired: preposition+article+rule_noun"
    number = sentence[start:end]
    if not number:
        return ""
    for earlier in re.finditer(re.escape(number) + r"(?![0-9.])", sentence[:start]):
        if earlier.start() > 0 and sentence[earlier.start() - 1] in "0123456789.":
            continue
        span = (earlier.start(), earlier.end())
        if span in busy:
            continue
        if _number_role(sentence, span[0], span[1], busy) == "rule":
            return "the repeat of a rule number"
    return ""


def _range_other_end(sentence: str, start: int, end: int) -> Optional[tuple[int, int]]:
    """The other end of ("X to Y", "from X to Y", "between X and Y"), or None."""
    after = sentence[end:]
    found = _RANGE_NEXT_TO.match(after)
    if found:
        return end + found.start(1), end + found.end(1)
    if _RANGE_BETWEEN_BEFORE.search(sentence[max(0, start - 20):start]):
        found = _RANGE_NEXT_AND.match(after)
        if found:
            return end + found.start(1), end + found.end(1)
    before = sentence[max(0, start - 40):start]
    offset = max(0, start - 40)
    found = _RANGE_PREVIOUS_TO.search(before) or _RANGE_PREVIOUS_AND.search(before)
    if found:
        return offset + found.start(1), offset + found.end(1)
    return None


def word_matches(word: str, token: str) -> bool:
    """Is ``token`` (a word of the sentence, lower case) the key word ``word``
    or one of its forms (Phase 1j batch 43)? The same word, its plural
    ("-s", "-es", "-ies" for "-y"), or a long form from WORD_FORMS. No other
    ending: "-ed", "-ing" and "-d" matched words that are no form of the
    key's word ("min" by "mind" and "mining", "stat" by "stated", "mean" by
    "meaning"; the batch's review), and bought nothing on the record."""
    if token == word or token in WORD_FORMS.get(word, ()):
        return True
    if token == word + "s":
        return True
    # "-es" only where English writes it (classes, indexes, matches), on a
    # word of four letters or more: not "states" for "stat", "poses" for
    # "pos" or "sees" for "se" (the batch's second look).
    if token == word + "es" and len(word) >= 4 and re.search(r"(?:s|x|z|ch|sh)$", word):
        return True
    return word.endswith("y") and token == word[:-1] + "ies"


#: A dataset variable's name inside a longer segment
#: ("X1RACE_White-non-Hispanic_vs_Hispanic-race-specified"): four or more
#: capitals and digits with a digit among them; an estimator id is not one.
_VARIABLE_TOKEN = re.compile(r"(?<![A-Za-z0-9])(?!M\d{1,2}(?![A-Za-z0-9]))(?=[A-Z0-9]*\d)[A-Z][A-Z0-9]{3,}(?![a-z])")
#: Containers whose next segment names one model or estimator
#: (all_models.XGBoost.auc, estimates.M4.se): batch 36's review, finding 6.
_MEMBER_CONTAINERS = frozenset({"all_models", "models", "estimates", "estimators", "model_results"})


def _is_member_key(segments: list[str]) -> bool:
    for index, segment in enumerate(segments[1:], 1):
        if _NUMERIC.match(segment):
            return True
        if _VARIABLE.match(segment) or _VARIABLE_TOKEN.search(segment):
            return True
        if index > 1 and _LEVEL.match(segment) and _VARIABLE.match(segments[index - 1]):
            return True
    return False


def run_members(entries: Mapping[str, Any]) -> set[str]:
    """The run's models and estimators: every segment that follows a member
    container (all_models.XGBoost.auc, estimates.M4.se) in any key."""
    members: set[str] = set()
    for key in entries:
        segments = [segment for segment in str(key).split(".") if segment]
        for index, segment in enumerate(segments[:-2]):
            if segment.lower() in _MEMBER_CONTAINERS:
                members.add(segments[index + 1])
    return members


def member_of(key: str, members: Optional[set[str]] = None) -> str:
    """The model or estimator a key belongs to ("" when none): a segment
    that follows a member container, or, with ``members``, any segment that
    names one of the run's models or estimators (roc_curves.XGBoost.auc,
    tuning.RandomForest.n_estimators): the second look's finding 1."""
    segments = [segment for segment in str(key).split(".") if segment]
    for index, segment in enumerate(segments[:-2]):
        if segment.lower() in _MEMBER_CONTAINERS:
            return segments[index + 1]
    if members:
        for segment in segments[1:-1]:
            if segment in members:
                return segment
    return ""


def _member_positions(member: str, positioned: list[tuple[str, int]]) -> list[int]:
    """Where the sentence names this model or estimator: as one word
    ("XGBoost", "M4") or by its words in a row ("random forest", "stacking
    ensemble", "logistic regression")."""
    joined = re.sub(r"[^a-z0-9]", "", member.lower())
    found = [position for token, position in positioned if joined and token == joined]
    words = [
        word.lower()
        for word in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", member)
        if word.lower() not in ("model",)
    ]
    if words:
        plain = [(token, position) for token, position in positioned if re.fullmatch(r"[a-z]+|\d+", token)]
        plain.sort(key=lambda item: item[1])
        ordered = []
        for token, position in plain:
            if not ordered or ordered[-1][1] != position:
                ordered.append((token, position))
        for index in range(len(ordered) - len(words) + 1):
            if [token for token, _ in ordered[index:index + len(words)]] == words:
                found.append(ordered[index][1])
    return sorted(set(found))


def _after_member(key: str, member: str) -> str:
    """The statistic a member's key names: its path after the member
    segment (results.estimates.M3.max_weight -> "max_weight")."""
    segments = [segment for segment in str(key).split(".") if segment]
    for index, segment in enumerate(segments[1:], 1):
        if segment == member:
            return ".".join(segments[index + 1:])
    return ""


def statistic_members(entries: Mapping[str, Any], members: Optional[set[str]] = None) -> dict[str, set[str]]:
    """Each member statistic of the run -> the members that have a key for it
    (Phase 1j batch 43): "se" -> {M1, ..., M5}; "max_weight" -> {M3}."""
    out: dict[str, set[str]] = {}
    for key in entries:
        member = member_of(key, members)
        if member:
            out.setdefault(_after_member(key, member), set()).add(member)
    return out


def member_turned_away(key: str, member: str, nearest_member: str, shared: Mapping[str, set[str]]) -> bool:
    """Is a member's key turned away for this number (Phase 1j batch 43)?

    A sentence that names another member is about that one: turned away. A
    sentence that names no member may still be offered the key when no other
    member of the run has a key for the same statistic (round 109: "the
    maximum control weight is 12.29" in a sentence on inverse-probability
    weighting, M3's only, never named "M3"). A statistic any estimator can
    report (ESTIMATE_STATISTICS: se, att, ci_lower, ...) and one that
    several members have are never offered without their member named.
    The cost that stays (the batch's review): one member's own statistic
    can be offered in a sentence about another member named only in words,
    when the values agree at the typed precision; batch 36's second look
    chose no offer over such a one, and this reopens it for those
    statistics. Round 110 reads every such offer against the member the
    sentence is about."""
    if not member or member == nearest_member:
        return False
    if nearest_member:
        return True
    statistic = _after_member(key, member)
    if statistic in ESTIMATE_STATISTICS or statistic.rsplit(".", 1)[-1] in ESTIMATE_STATISTICS:
        return True
    return len(shared.get(statistic, ())) > 1


def nearest_member_before(members: set[str], positioned: list[tuple[str, int]], start: int) -> str:
    """The model or estimator named nearest before the number ("" when none)."""
    best = ("", -1)
    for member in members:
        before = [position for position in _member_positions(member, positioned) if position < start]
        if before and max(before) > best[1]:
            best = (member, max(before))
    return best[0]


def key_words(key: str) -> list[str]:
    """The distinctive words of a key's own name, or [] when it may not be tied."""
    segments = [segment for segment in str(key).split(".") if segment]
    if not segments or _is_member_key(segments):
        return []
    for segment in reversed(segments):
        parts = [part for part in re.split(r"[_\-]+", segment.lower()) if part]
        merged: list[str] = []
        carry = ""
        for part in parts:
            if len(part) == 1 and part.isalpha():
                carry += part
                continue
            merged.append(carry + part if carry else part)
            carry = ""
        if carry:
            merged.append(carry)
        distinctive = [
            word for word in merged
            if word not in GENERIC and not _MODEL_ID.match(word) and not _NUMERIC.match(word)
        ]
        if distinctive:
            return distinctive
    return []


def _positioned_words(sentence: str) -> list[tuple[str, int]]:
    """Every word, hyphen-joined word and 3-to-6-letter initials, with where it starts."""
    out: list[tuple[str, int]] = []
    for match in re.finditer(r"[A-Za-z0-9]+", sentence):
        out.append((match.group(0).lower(), match.start()))
    for match in re.finditer(r"[A-Za-z0-9]+(?:[-‐‑]+[A-Za-z0-9]+)+", sentence):
        out.append((re.sub(r"[-‐‑]", "", match.group(0).lower()), match.start()))
    spaced = re.sub(r"[-‐‑]", " ", sentence)
    content = [
        (match.group(0).lower(), match.start())
        for match in re.finditer(r"[A-Za-z]+", spaced)
        if match.group(0).lower() not in _STOP
    ]
    for size in range(2, 7):
        for first in range(0, len(content) - size + 1):
            initials = "".join(word[0] for word, _ in content[first:first + size])
            if len(initials) >= 3:
                out.append((initials, content[first][1]))
    return out


_PERCENT_AFTER = re.compile(r"^\s*(?:\\?%|percent\b|per cent\b|percentage)", re.I)


def _unit_clash(rendered: str, sentence: str, end: int) -> bool:
    """A key that prints its own percent sign is never set beside a typed one
    ("8.4\\%%"); review of 2026-11-17, finding L item 5."""
    if not rendered.rstrip().endswith("%"):
        return False
    return bool(_PERCENT_AFTER.match(sentence[end:end + 20]))


def _window_end(sentence: str, end: int) -> int:
    after = [match for match in re.finditer(r"\S+", sentence) if match.start() >= end]
    return after[:WINDOW_AFTER][-1].end() if after else end


def _name_distance(words: list[str], positioned: list[tuple[str, int]], start: int, limit: int) -> Optional[tuple[int, int]]:
    """(0, distance) when every word of the key's name stands before the
    number, (1, distance) when some stand only after it, or None when one is
    missing. A statistic is named before its number ("an RMSEA of .06", "a
    Tucker-Lewis index of at least .95"); a name after the number counts only
    when no key is named before it (the next clause's name must not win)."""
    worst = -1
    side = 0
    for word in words:
        # Phase 1j batch 43: a key word is matched by its forms too
        # ("max" by "maximum", "clip" by "clipped"): word_matches.
        before = [start - position for token, position in positioned if word_matches(word, token) and position < start]
        after = [position - start for token, position in positioned if word_matches(word, token) and start <= position < limit]
        if before:
            worst = max(worst, min(before))
        elif after:
            side = 1
            worst = max(worst, min(after))
        else:
            return None
    return side, worst


def offered_keys(
    sentence: str,
    start: int,
    end: int,
    entries: Mapping[str, Mapping[str, Any]],
    superseded: Callable[[str], bool] = lambda key: False,
) -> dict[str, Any]:
    """The keys offered for the typed number at sentence[start:end].

    ``entries`` is the pipeline's own reading of numbers.tex
    (src.released_facts.numbers_tex_entries): key -> {kind, label, rendered,
    value}. Returns {"number", "role", "offered": [{key, label, rendered,
    words, distance}], "equal_value": n, "cut": bool}.
    """
    number = sentence[start:end]
    record: dict[str, Any] = {
        "number": number,
        "role": number_role(sentence, start, end),
        "offered": [],
        "equal_value": 0,
        "cut": False,
    }
    parsed = typed_number(number)
    if parsed is None:
        return record
    value, places = parsed
    positioned = _positioned_words(sentence)
    limit = _window_end(sentence, end)
    members = run_members(entries)
    nearest_member = nearest_member_before(members, positioned, start) if members else ""
    shared = statistic_members(entries, members) if members else {}
    named: list[dict[str, Any]] = []
    for key, entry in entries.items():
        recorded = entry.get("value")
        if isinstance(recorded, bool) or not isinstance(recorded, (int, float)):
            continue
        if math.isnan(float(recorded)) or round(float(recorded), places) != round(value, places):
            continue
        record["equal_value"] += 1
        if str(entry.get("kind") or "").lower() == "count":
            continue
        if superseded(key):
            continue
        if (record["role"] == "rule") != is_rule_key(key):
            continue
        if _unit_clash(str(entry.get("rendered") or ""), sentence, end):
            continue
        words = key_words(key)
        if not words:
            continue
        member = member_of(key, members)
        if member_turned_away(key, member, nearest_member, shared):
            # Sibling keys (one per model or estimator) share a statistic's
            # name: only the key of the model named nearest before the
            # number may be offered (second look, finding 1); a statistic of
            # one member only needs no name (batch 43).
            continue
        distance = _name_distance(words, positioned, start, limit)
        if distance is None:
            continue
        named.append({
            "key": key,
            "label": str(entry.get("label") or ""),
            "rendered": str(entry.get("rendered") or ""),
            "words": words,
            "distance": distance,
        })
    if named:
        nearest = min(item["distance"] for item in named)
        named = [item for item in named if item["distance"] == nearest]
        named.sort(key=lambda item: item["key"])
        for item in named:
            item["distance"] = list(item["distance"])
    record["cut"] = len(named) > MAX_OFFERED
    record["offered"] = named[:MAX_OFFERED]
    return record


def offered_for_sentence(
    sentence: str,
    spans: Iterable[tuple[int, int]],
    entries: Mapping[str, Mapping[str, Any]],
    superseded: Callable[[str], bool] = lambda key: False,
) -> list[dict[str, Any]]:
    """offered_keys for each marked span of one sentence, in order."""
    return [offered_keys(sentence, start, end, entries, superseded) for start, end in spans]


def named_rule_keys(
    sentence: str,
    start: int,
    end: int,
    entries: Mapping[str, Mapping[str, Any]],
    superseded: Callable[[str], bool] = lambda key: False,
) -> list[dict[str, Any]]:
    """The rule keys the sentence names at a "rule" number, whatever value
    they print (Phase 1j batch 40).

    The offer test of offered_keys without its value test: a rule key, not
    a count, not superseded, not one group's or one list member's, named by
    the sentence near the number, the nearest so named. The number rule
    keeps a typed threshold as it stands; when one of these prints another
    value, the kept number is recorded as differing, for the readers.
    Returns [{key, value, rendered}], or [] for a number whose role is not
    "rule".
    """
    if number_role(sentence, start, end) != "rule":
        return []
    positioned = _positioned_words(sentence)
    limit = _window_end(sentence, end)
    members = run_members(entries)
    nearest_member = nearest_member_before(members, positioned, start) if members else ""
    shared = statistic_members(entries, members) if members else {}
    named: list[dict[str, Any]] = []
    for key, entry in entries.items():
        recorded = entry.get("value")
        if isinstance(recorded, bool) or not isinstance(recorded, (int, float)):
            continue
        if math.isnan(float(recorded)):
            continue
        if str(entry.get("kind") or "").lower() == "count":
            continue
        if superseded(key) or not is_rule_key(key):
            continue
        words = key_words(key)
        if not words:
            continue
        member = member_of(key, members)
        if member_turned_away(key, member, nearest_member, shared):
            continue
        distance = _name_distance(words, positioned, start, limit)
        if distance is None:
            continue
        named.append({
            "key": key,
            "value": float(recorded),
            "rendered": str(entry.get("rendered") or ""),
            "distance": distance,
        })
    if named:
        nearest = min(item["distance"] for item in named)
        named = [item for item in named if item["distance"] == nearest]
    for item in named:
        item.pop("distance", None)
    named.sort(key=lambda item: item["key"])
    return named


def rule_number_verdict(
    number: str,
    offer: Mapping[str, Any],
    named: list[Mapping[str, Any]],
) -> tuple[str, Optional[str]]:
    """("verified", key), ("unverified", None) or ("differs", None) for a
    typed number whose role is "rule" (Phase 1j batch 40). The number is kept
    as typed in every case; the verdict is a record for the readers.

    Verified: a rule key is offered for it (the same printed value, named by
    the sentence). Differs: no key is offered, but a rule key the sentence
    names prints another value (a percent counts as its fraction). That is
    often no error (a paper contrasts the conventional .50 with its own
    trained threshold, or names a hypothetical fit) and the host cannot tell
    which, so it is read, not sent (the replay on the recorded texts: round
    108's ".50" sentence would have been sent back). Unverified: the record
    names no such rule.
    """
    offered = list(offer.get("offered") or [])
    if offered:
        return "verified", str(offered[0]["key"])
    parsed = typed_number(number)
    if parsed is None or not named:
        return "unverified", None
    value, places = parsed
    for item in named:
        recorded = float(item["value"])
        # Phase 1j batch 43: compared at the coarser of the two precisions,
        # each scale at its own (the printed places, two more at 0.01, two
        # fewer at 100, never below 0). numbers.tex prints round 109's
        # caliper as 0.03; the typed 0.0279 is that value, not another one.
        printed = typed_number(str(item.get("rendered") or "").replace("%", "").strip())
        for scale, shift in ((1.0, 0), (100.0, -2), (0.01, 2)):
            at = places if printed is None else min(places, max(printed[1] + shift, 0))
            if round(recorded * scale, at) == round(value, at):
                return "unverified", None
    return "differs", None
