r"""Registry drafts that carry where every claim came from.

Brief section 7, "Domain knowledge for unseen datasets": extending the Tier-2
registry generator so that a new dataset is ingested (codebook, user manual,
data), the draft registry gives **every field a provenance (document and page)
and a confidence**, and the draft is **validated against the actual data**
before it can be reviewed into Tier 1.

The existing scripts/onboard_dataset.py profiles a CSV and emits a Tier-2 draft
with inferred types. What it does not do is say WHERE a label or a missing-value
code came from, or how sure it is, and nothing checks the draft against the
file. This module is that layer:

    parse_codebook(text)   -> CodebookEntry(code, label, page, notes)
    propose_fields(...)    -> FieldDraft with provenance + confidence
    validate_against_data  -> what the data confirms, contradicts, or cannot test
    render_registry        -> YAML that refuses to claim Tier 1

Confidence is a small, explicit scale rather than a float nobody can calibrate:

    documented   the codebook states it, and the data agrees
    inferred     derived from the codebook by a rule (pattern, range, prefix)
    unverified   the data agrees but no document says it
    contradicted the data disagrees -- always a blocker for Tier 1

No model, no network. Every rule below is a regex or a comparison.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

DOCUMENTED = "documented"
INFERRED = "inferred"
UNVERIFIED = "unverified"
CONTRADICTED = "contradicted"

#: A draft may be reviewed into Tier 1 only when nothing is contradicted and a
#: human has signed off. A machine never promotes its own draft.
TIER_DRAFT = 2
TIER_REVIEWED = 1

#: A codebook entry, as printed: a code, its label, and the page it was on.
_ENTRY_RE = re.compile(
    r"^\s*(?P<code>[A-Za-z][A-Za-z0-9_]{1,40})\s*(?:=|:|\s{2,})\s*(?P<label>.+?)\s*$"
)
_MISSING_LINE = re.compile(
    r"^\s*(?P<code>-?\d{1,3}|\.|[A-Z])\s*(?:=|:|\s{2,})\s*"
    r"(?P<label>[^:]{0,60}?(?:missing|not ascertained|refused|don't know|"
    r"legitimate skip|not applicable|suppressed)[^:]{0,40})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CodebookEntry:
    code: str
    label: str
    page: int
    line: int = 0
    pointer: str = ""
    storage: str = ""


@dataclass(frozen=True)
class MissingCode:
    variable: str
    code: str
    label: str
    page: int


@dataclass
class FieldDraft:
    name: str
    label: str
    type: str
    provenance: dict[str, Any]
    confidence: str
    missing_codes: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "type": self.type,
            "provenance": dict(self.provenance),
            "confidence": self.confidence,
            "missing_codes": list(self.missing_codes),
            "notes": list(self.notes),
        }


@dataclass
class Validation:
    """What the data said about a draft."""

    name: str
    present: bool
    observed_type: str = ""
    n_missing: int = 0
    missing_codes_seen: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def contradicts(self) -> bool:
        return bool(self.problems)


def parse_codebook(text: str) -> tuple[list[CodebookEntry], list[MissingCode]]:
    """Extract variable entries and missing-value codes from a codebook.

    Pages are tracked from a form-feed or an explicit "Page N" marker, because
    provenance without a page is provenance nobody can check.
    """
    entries: list[CodebookEntry] = []
    missing: list[MissingCode] = []
    page = 1
    current_variable = ""
    for line_number, line in enumerate((text or "").splitlines(), start=1):
        if "\f" in line:
            page += line.count("\f")
        page_match = re.search(r"\bpage\s+(\d{1,4})\b", line, re.IGNORECASE)
        if page_match:
            page = int(page_match.group(1))
        missing_match = _MISSING_LINE.match(line)
        if missing_match and current_variable:
            missing.append(
                MissingCode(
                    variable=current_variable,
                    code=missing_match.group("code"),
                    label=missing_match.group("label").strip(),
                    page=page,
                )
            )
            continue
        entry = _ENTRY_RE.match(line)
        if not entry:
            continue
        code = entry.group("code")
        label = entry.group("label").strip()
        if code.isupper() or "_" in code or re.match(r"^[A-Z]{1,2}\d", code):
            entries.append(CodebookEntry(code=code, label=label, page=page,
                                         line=line_number))
            current_variable = code
    return entries, missing


def parse_json_codebook(text: str) -> list[CodebookEntry]:
    """Parse an R-style variable dump (object / rows / columns / variables).

    Four of the datasets the owner supplied ship their variable documentation as
    a JSON dump rather than a printed codebook (CHEM97, Project STAR, and the
    Excel codebooks for PISA and Leiden after conversion). A JSON entry has no
    page, so provenance is the JSON pointer instead: variables[3].name. A
    pointer is checkable in a way 'somewhere in the manual' is not.
    """
    try:
        data = json.loads(text)
    except ValueError:
        return []
    variables = data.get('variables') if isinstance(data, dict) else None
    if not isinstance(variables, list):
        return []
    entries: list[CodebookEntry] = []
    for index, variable in enumerate(variables):
        if not isinstance(variable, dict):
            continue
        name = str(variable.get('name') or '').strip()
        if not name:
            continue
        storage = str(variable.get('storage_class') or 'unknown')
        levels = variable.get('factor_levels')
        label = storage
        if isinstance(levels, list) and levels:
            label = f"{storage} with {len(levels)} level(s)"
        entries.append(
            CodebookEntry(
                code=name,
                label=label,
                page=0,
                line=index,
                pointer=f"variables[{index}]",
                storage=storage,
            )
        )
    return entries


def detect_codebook_format(text: str) -> str:
    """Return "json" for an R-style dump, "text" for a printed codebook."""
    stripped = (text or '').lstrip()
    if stripped.startswith("{") and '"variables"' in stripped:
        return "json"
    return "text"

def _infer_type(series: Any) -> str:
    import pandas as pd

    if pd.api.types.is_numeric_dtype(series):
        nunique = series.dropna().nunique()
        return "categorical" if nunique <= 10 else "continuous"
    return "categorical"


def _norm_code(value: Any) -> str:
    """One spelling for a code, so -8 and -8.0 compare equal.

    The first version compared str(-8.0) with str(-8) and reported a
    documented missing code as never occurring -- a false contradiction,
    which is the one failure mode that blocks a draft from review.
    """
    text = str(value).strip()
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    if number.is_integer():
        return str(int(number))
    return text


def propose_fields(
    entries: Iterable[CodebookEntry],
    missing: Iterable[MissingCode],
) -> list[FieldDraft]:
    """Fields proposed from the codebook, with provenance and confidence.

    Everything here is INFERRED: a codebook tells us a variable exists and what
    it is called, not what its values mean in this file. The type is filled in
    later by validate_against_data, which can then raise the confidence.
    """
    by_variable: dict[str, list[MissingCode]] = {}
    for code in missing:
        by_variable.setdefault(code.variable, []).append(code)
    drafts: list[FieldDraft] = []
    for entry in entries:
        codes = by_variable.get(entry.code, [])
        drafts.append(
            FieldDraft(
                name=entry.code,
                label=entry.label,
                type="categorical" if entry.storage == "factor" else "unknown",
                provenance={
                    "source": "codebook",
                    "page": entry.page,
                    "line": entry.line,
                    "pointer": entry.pointer,
                    "quote": entry.label,
                },
                confidence=INFERRED,
                missing_codes=[
                    {"code": c.code, "label": c.label, "page": c.page}
                    for c in codes
                ],
            )
        )
    return drafts


def validate_against_data(drafts: list[FieldDraft], frame: Any) -> list[Validation]:
    """Check each draft against the actual data.

    A missing variable, a documented categorical that is continuous in the
    file, or a documented missing code that never occurs are all recorded.
    Only the first is a contradiction; the others are notes, because a code
    can legitimately be absent from a subsample.
    """
    import pandas as pd  # noqa: F401  (kept for the dtype helpers)

    columns = set(getattr(frame, "columns", []))
    results: list[Validation] = []
    for draft in drafts:
        if draft.name not in columns:
            results.append(
                Validation(
                    name=draft.name,
                    present=False,
                    problems=[
                        "the codebook documents this variable but the data does "
                        "not contain it"
                    ],
                )
            )
            continue
        series = frame[draft.name]
        observed = _infer_type(series)
        result = Validation(
            name=draft.name, present=True, observed_type=observed,
            n_missing=int(series.isna().sum()),
        )
        if draft.type != "unknown" and draft.type != observed:
            # R factors are stored as integers in a CSV: an identifier or group
            # code documented as a factor arrives here looking numeric. That is a
            # STORAGE difference, not a data defect, so it is a note rather than a
            # contradiction -- and the documented type is kept, because a field
            # called id with 11,598 levels is not a continuous measurement.
            if draft.type == "categorical" and observed == "continuous":
                draft.notes.append(
                    "documented as categorical factor; stored numerally in the CSV"
                )
            else:
                result.problems.append(
                    f"documented as {draft.type}, observed as {observed}"
                )
        codes = {_norm_code(c["code"]) for c in draft.missing_codes}
        if codes:
            seen = {_norm_code(v) for v in series.dropna().unique()[:200]}
            result.missing_codes_seen = sorted(codes & seen)
            absent = sorted(codes - seen)
            if absent:
                result.problems.append(
                    "documented missing code(s) never occur in the data: "
                    + ", ".join(absent[:5])
                )
        if draft.type == "unknown":
            draft.type = observed
        draft.confidence = DOCUMENTED if not result.problems else CONTRADICTED
        if result.problems:
            draft.notes.extend(result.problems)
        results.append(result)
    return results


def build_draft(
    codebook_text: str,
    frame: Any,
    *,
    dataset_name: str,
) -> dict[str, Any]:
    """The whole draft: parse, propose, validate, and refuse Tier 1."""
    if detect_codebook_format(codebook_text) == "json":
        entries = parse_json_codebook(codebook_text)
        missing: list[MissingCode] = []
    else:
        entries, missing = parse_codebook(codebook_text)
    drafts = propose_fields(entries, missing)
    validations = validate_against_data(drafts, frame)
    contradicted = [v.name for v in validations if v.contradicts]
    absent = [v.name for v in validations if not v.present]
    return {
        "name": dataset_name,
        "tier": TIER_DRAFT,
        "tier_note": (
            "Machine-generated draft. Tier 1 requires a human review of every "
            "field's provenance and confidence; this file cannot promote itself."
        ),
        "provenance": {
            "source": "codebook",
            "n_entries": len(entries),
            "n_missing_codes": len(missing),
        },
        "fields": [d.to_dict() for d in drafts],
        "validation": {
            "n_fields": len(drafts),
            "n_contradicted": len(contradicted),
            "contradicted": contradicted,
            "absent_from_data": absent,
            "ready_for_review": not contradicted and not absent and bool(drafts),
        },
    }

