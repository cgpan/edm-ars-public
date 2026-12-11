"""The host's words for a declared median split, in the spec the agents read.

Phase 1j batch 33. Since batch 30 the host holds the design files of a
causal run with a declared median split to its own rule: 1 where the
value is AT OR ABOVE the median, 0 below (src/treatment_facts.py). The
ProblemFormulator words the split as it likes, and the Writer copies its
words. In round 106 the run's spec said "above-median ... versus
at-or-below-median" in its research question and "at or above ... strictly
below" in its treatment contrast, and the paper printed both, three times
each, on the 3,524 of 14,042 students who sit on the median. Of the 22
recorded Phase 1j specs with a median split, 2 hold both wordings and 1
only the contrary one; of all 94 recorded, 14 hold a contrary wording
(reviews/n29/b33/detector_output.txt in the builder's folder).

The host looks at ``research_question``, ``treatment_contrast`` and every
string under ``treatment`` (a nested contrast or an operationalization
detail among them) for a contrary wording of the split, and replaces it
from a closed list with the host's wording. Every string under
``treatment`` is read as a definition of the split: a sentence there that
discusses the other rule (a planned sensitivity analysis, say) is rewritten
too. Detection and replacement use the same patterns:
- a phrase ("at or below", "at-or-below", "at-or below", "strictly above")
  counts only between word boundaries, with the word "median" within 60
  characters after it;
- a comparison symbol ("<=", "≤", a bare ">") counts only right after the
  treatment variable's own name, with "median" within 40 characters after
  it.
So "SES > 0 ... median" and "p <= .05 ... median" are not touched (the
batch's review). Known gaps: "at or below it", with "median" only before
it, is not caught, and neither window crosses a ".", ";" or line end, so a
decimal or an abbreviation between the wording and "median" ("X1MTHEFF >
0.10, the analytic-sample median") stops the match. What the broad detector
(a contrary phrase in a sentence that holds "median") still finds in these
fields after the repair is recorded, so that a gap shows when the wording
stands in the same sentence as "median"; one cut off from it by an
abbreviation's full stop or a semicolon does not.
Hits of the broad detector in any other field are recorded and not
changed: every agent and the findings memory read the whole spec, and 93 of
94 recorded specs use loose labels such as "above-median" that are not
contrary. A spec repaired in these fields can still state the contrary rule
elsewhere (6 of the 14 recorded ones do, in 12 other fields, all
recorded), and then contradicts itself there.
"""
from __future__ import annotations

import copy
import json
import os
import re
from typing import Any, Optional

MEDIAN_SPLIT = "median_split_binary"
RECORD_FILE = "tie_word_reconciliation.json"
SCHEMA = "tie-word-reconciliation/1"
_NEAR_MEDIAN = r"(?=[^.;\n]{0,60}?\bmedian)"

#: The phrases, each with the host's words ("at-or-below-median" becomes
#: "below-median": the separator before "median" is kept).
PHRASES: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bat[\s-]+or[\s-]+below\b" + _NEAR_MEDIAN, re.I), "below"),
    (re.compile(r"\bstrictly[\s-]+above\b" + _NEAR_MEDIAN, re.I), "at or above"),
)

#: The broad detector, for the record of other fields only.
BROAD = re.compile(r"\bat[\s-]+or[\s-]+below\b|\bstrictly[\s-]+above\b|<=|≤|(?<![<>=≥-])>(?![=])", re.I)


def _symbols(variable: str) -> tuple[tuple[re.Pattern, str], ...]:
    """The comparison symbols right after the treatment variable's name."""
    if not variable:
        return ()
    name = re.escape(variable)
    return (
        (re.compile(r"(\b" + name + r"\s*)(?:<=|≤)(?=[^.;\n]{0,40}?\bmedian)", re.I), r"\1<"),
        (re.compile(r"(\b" + name + r"\s*)>(?![=])(?=[^.;\n]{0,40}?\bmedian)", re.I), r"\1>="),
    )


def _patterns(variable: str):
    return PHRASES + _symbols(variable)


def contrary_phrases(text: str, variable: str = "") -> list[str]:
    """The contrary wordings of the split in a text, by the same patterns the repair uses."""
    found: list[str] = []
    for pattern, _words in _patterns(variable):
        found.extend(match.group(0).strip() for match in pattern.finditer(str(text or "")))
    return found


def _broad(text: str) -> list[str]:
    found: list[str] = []
    for sentence in re.split(r"(?<=[.;!?])\s+|\n+", str(text or "")):
        if re.search(r"median", sentence, re.I):
            found.extend(match.group(0) for match in BROAD.finditer(sentence))
    return found


def _repair_text(text: str, variable: str) -> str:
    for pattern, words in _patterns(variable):
        text = pattern.sub(words, text)
    return text


def _strings(node: Any, path: str = ""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _strings(value, f"{path}[{index}]")
    elif isinstance(node, str):
        yield path, node


def _map_strings(node: Any, function) -> Any:
    if isinstance(node, str):
        return function(node)
    if isinstance(node, dict):
        return {key: _map_strings(value, function) for key, value in node.items()}
    if isinstance(node, list):
        return [_map_strings(value, function) for value in node]
    return node


def _is_median_split(spec: dict) -> bool:
    treatment = spec.get("treatment")
    return isinstance(treatment, dict) and treatment.get("operationalization") == MEDIAN_SPLIT


def _variable(spec: dict) -> str:
    treatment = spec.get("treatment") if isinstance(spec.get("treatment"), dict) else {}
    return str(treatment.get("variable") or "")


def host_contrast(spec: dict) -> str:
    """The treatment contrast in the host's words."""
    variable = _variable(spec) or "the treatment variable"
    return (
        f"Treated = students whose {variable} is at or above the median of the students with an "
        f"outcome and a value of {variable}; control = students below that median. The median is "
        "taken on those students, unweighted, before the split into training and test sets."
    )


#: The fields the repair may change.
FIELDS = ("research_question", "treatment_contrast", "treatment")


def reconcile_tie_words(
    locked_research_spec: Optional[dict], spec: Optional[dict]
) -> tuple[Optional[dict], Optional[dict]]:
    """(spec, record): the spec with the host's words for a median split.

    ``locked_research_spec`` is the spec the caller reconciles against: the
    locked spec, or, on a revision without one, the previous cycle's spec
    (src/orchestrator.py, the revision call). The record is None when the
    spec declares no median split, or when neither the list nor the broad
    detector finds anything in any field.
    """
    if not isinstance(spec, dict) or not _is_median_split(spec):
        return spec, None
    variable = _variable(spec)
    found = {field: [p for _path, text in _strings(spec.get(field)) for p in contrary_phrases(text, variable)] for field in FIELDS if field in spec}
    elsewhere = [
        {"field": path, "phrase": phrase}
        for path, text in _strings(spec)
        if path.split(".")[0].split("[")[0] not in FIELDS
        for phrase in _broad(text)
    ]
    repaired = copy.deepcopy(spec)
    changes = []
    for field in FIELDS:
        if not found.get(field):
            continue
        before = spec[field]
        after = _map_strings(before, lambda text: _repair_text(text, variable))
        how = "replaced from the closed list"
        left = [p for _path, text in _strings(after) for p in contrary_phrases(text, variable)]
        if left:
            # One pass of the list can leave a wording only in a text such as
            # "at or at or below below the median", where the replacement
            # itself forms the phrase again. The contrast is never written
            # into the question.
            if field == "research_question":
                locked_question = locked_research_spec.get("research_question") if isinstance(locked_research_spec, dict) else None
                if isinstance(locked_question, str) and locked_question.strip() and not contrary_phrases(locked_question, variable):
                    after = locked_question
                    how = (
                        "returned to the reference question (the locked spec's; on a revision without a locked "
                        "spec, the previous cycle's): a contrary wording was left after the closed list"
                    )
                else:
                    how = "replaced from the closed list as far as it goes; left, with no reference question to return to: " + "; ".join(left)
            else:
                rule = host_contrast(spec)
                after = _map_strings(after, lambda text: rule if contrary_phrases(text, variable) else text)
                how = "replaced from the closed list; each string still holding a contrary wording written from the host's rule"
        repaired[field] = after
        changes.append({"field": field, "how": how, "contrary": found[field], "before": before, "after": after})
    # What the broad detector still finds where the repair may change: a gap
    # of the list, or a phrase that is not about the split ("SES > 0").
    after_repair = [
        {"field": path, "phrase": phrase}
        for field in FIELDS
        if field in repaired
        for path, text in _strings(repaired[field], field)
        for phrase in _broad(text)
    ]
    if not changes and not elsewhere and not after_repair:
        return spec, None
    record = {
        "rule": "a declared median split is 1 where the value is at or above the median, 0 below (src/treatment_facts.py)",
        "changes": changes,
        "contrary_elsewhere_not_changed": elsewhere,
        "broad_detector_after_repair": after_repair,
    }
    return repaired, record


def write_record(output_dir: str, record: Optional[dict], where: str = "") -> Optional[str]:
    """Add one application to the run's record, saying where it ran.

    An application that changed a field, found a contrary wording in
    another field, or left one the broad detector still finds, adds an
    entry; one that found nothing (no record) adds nothing. Nothing is
    overwritten: the ProblemFormulator's call and the orchestrator's later
    calls on the same spec each keep their entry, and an earlier file that
    cannot be read in this shape is kept in the new one as text. An earlier
    file that cannot be read at all (not UTF-8) raises, and is not touched.
    """
    if not record or not output_dir:
        return None
    if not (
        record.get("changes")
        or record.get("contrary_elsewhere_not_changed")
        or record.get("broad_detector_after_repair")
    ):
        return None
    path = os.path.join(output_dir, RECORD_FILE)
    document: dict = {"schema": SCHEMA, "applications": []}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        try:
            loaded = json.loads(text)
        except ValueError:
            loaded = None
        if isinstance(loaded, dict) and isinstance(loaded.get("applications"), list):
            document = loaded
        else:
            document["earlier_file_not_read"] = text
    document["applications"].append(dict(record, where=where))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")
    return path
