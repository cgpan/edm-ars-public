"""Deterministic audit of reported numbers and software versions (Phase 1d §2.2).

Formatting comes from types, not from rewriting text. The released p1j paper
proves why this module exists: its numbers.tex rendered an AUC interval as
"[0.76, 0.82]" because a list-valued CI key had no type, its mean squares as
".08" because the parent "icc" leaked a bounded type into a child, every
negative value carried an ASCII hyphen, and a blanket prose rewrite had
damaged "imbalanced-learn 0.12.4" into ".12.4". The formatter was fixed
(src/numbers.py); this module is the check that the artifact actually matches
the fixed formatter, so a release cannot ship the same defects again.

The audit is deterministic and uses no model. It reads what the reader sees
where it can:

* numbers.tex, compared against a type recomputed from results.json (so a
  stale or hand-edited numbers.tex is flagged even when the pipeline's own
  formatter is now correct);
* paper.tex prose, for unkeyed decimals and literal ASCII minus signs;
* references.bib, for escaping inside DOI/URL fields;
* paper.pdf (optional, via pypdf) only to attach a page number to a finding.

Stable public API (frozen for the release/finalize track):

    audit_numbers(output_dir, ...) -> list[dict]
    audit_tex(tex, ...) -> list[dict]
    prose_decimal_spans(tex, ...) -> list[dict]
    prose_unkeyed_decimal_spans(tex, ...) -> list[dict]

Every finding is a dict with:

    code      stable identifier (see SEVERITY / CODE_ORDER below)
    severity  "critical" | "major" | "minor"
    where     "paper.tex:119", "numbers.tex:52", "references.bib:14"
    snippet   the offending text, whitespace-normalised, <= 240 chars
    page      PDF page (1-based) when it could be resolved, else None
    span      {"start", "end"} char offsets when available, else None
    key       number key when the finding is about a \val key, else None
    detail    human-readable explanation

Finding codes (stable; the release track maps them to release signals):
    leading_zero_bounded   bounded statistic printed with a leading zero (F5)
    leading_zero_missing   unbounded statistic printed without one (F5)
    count_as_decimal       a count rendered as "0.00" instead of "0" (F17)
    hyphen_as_minus        ASCII "-" before a digit (F6)
    negative_zero          "-0.00"/"-.00"/"-0.000" (F6)
    version_mangled        software version damaged by a rewrite (F1)
    protected_span_edit    escaping inside URL/DOI/bibliography (F4)
    prose_unkeyed_decimal  decimal in prose, neither a \val key nor a number
                           attributed to a cited work (Phase 1c rule)
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Optional

from src import numbers as number_module
from src import versions as version_module
from src.latex_repair import (
    _BIBLIOGRAPHY_ENVS,
    _TABULAR_ENVS,
    _VERBATIM_ENVS,
    protected_spans,
)

#: Severity per finding code. A mangled version or a broken link is what the
#: owner saw first; a formatting deviation is major because a journal reader
#: sees it on a first read.
SEVERITY: dict[str, str] = {
    "leading_zero_bounded": "major",
    "leading_zero_missing": "major",
    "count_as_decimal": "major",
    "hyphen_as_minus": "major",
    "negative_zero": "major",
    "version_mangled": "critical",
    "protected_span_edit": "critical",
    "prose_unkeyed_decimal": "major",
}

CODE_ORDER: tuple[str, ...] = tuple(SEVERITY)

#: Minimum width of a rendered value before a PDF page may be attributed.
_NUMBER_ENTRY = re.compile(
    r"^% (?P<source>.+?)  \[(?P<kind>[a-z_]+)\]  \((?P<label>.*)\)$"
)
_MACRO_ENTRY = re.compile(
    r"^\\expandafter\\newcommand\\csname num@(?P<key>.+?)\\endcsname\{(?P<rendered>.*)\}$"
)

#: A decimal in prose. Excludes the second dot of a version (0.12.4), and a
#: trailing sentence period is allowed. The sign may be ASCII or U+2212; the
#: sign is reported by the hyphen/negative-zero findings, not by this one.
_PROSE_DECIMAL = re.compile(r"(?<![A-Za-z0-9_.])[-\u2212]?(?:\d+)?\.\d+(?![A-Za-z0-9_])(?!\.\d)")

_HYPHEN_MINUS = re.compile(r"(?<![A-Za-z0-9_.-])-(?=\d)")

_NEGATIVE_ZERO = re.compile(r"(?<![\d.])[-\u2212]0?\.0+(?![\d])")

_CITATION = re.compile(
    r"\\(?:[A-Za-z]*cite[A-Za-z]*|Citep?|Textcite)\*?(?:\[[^\]]*\])*\{([^{}]*)\}"
)

_CITATION_NAME = re.compile(
    r"\b[A-Z][A-Za-z'\u2019-]+"
    r"(?:\s+(?:and|&)\s+[A-Z][A-Za-z'\u2019-]+| et al\.)?"
    r"\s*\((\d{4})\)"
)

_BOUNDED_WORD = re.compile(
    r"(?i)\b(AUCs?|AUROCs?|accurac(?:y|ies)|balanced accuracy|precision|recall|"
    r"sensitivity|specificity|F1(?: score)?|R2|R\u00b2|Brier(?: score)?|ECE|"
    r"expected calibration error|ICC|intraclass correlation|kappa|correlation|"
    r"propensity(?: score)?|standardized loadings?|shares?|proportions?|rates?|"
    r"loadings?|area under the (?:ROC )?curve)\b[^.;\n]{0,40}?\b0\.\d+"
)

_URL_ARG = re.compile(r"\\(?:url|doi)\s*\{([^{}]*)\}")
_HREF_URL_ARG = re.compile(r"\\href\s*\{([^{}]*)\}")


# -- small helpers ----------------------------------------------------------


def _finding(
    code: str,
    where: str,
    snippet: str,
    *,
    detail: str = "",
    page: Optional[int] = None,
    span: Optional[dict[str, int]] = None,
    key: Optional[str] = None,
    **extra: Any,
) -> dict[str, Any]:
    finding: dict[str, Any] = {
        "code": code,
        "severity": SEVERITY.get(code, "major"),
        "where": where,
        "snippet": " ".join(str(snippet).split())[:240],
        "page": page,
        "span": span,
        "key": key,
        "detail": detail or code,
    }
    finding.update(extra)
    return finding


def _line_of(text: str, position: int) -> int:
    return text.count("\n", 0, max(0, position)) + 1


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def _read_json(path: str) -> Optional[dict[str, Any]]:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _plain(rendered: str) -> str:
    """A rendered numbers.tex value as a reader sees it."""
    return rendered.replace(number_module.MINUS, "\u2212").replace("{,}", ",")


# -- masking: what is NOT prose --------------------------------------------


def _protected_mask(tex: str) -> bytearray:
    """1 = not prose (protected span, math, comment, verbatim/bibliography).

    A decimal inside \\val{...}, \\url{...}, a comment or a table cell is not a
    typed number in prose, and must not be reported as one.
    """
    n = len(tex)
    mask = bytearray(n)

    def mark(start: int, end: int) -> None:
        start = max(0, start)
        end = min(end, n)
        for position in range(start, end):
            mask[position] = 1

    for start, end, _text in protected_spans(tex):
        mark(start, end)

    protected_envs = set(_VERBATIM_ENVS) | set(_BIBLIOGRAPHY_ENVS) | set(_TABULAR_ENVS)
    stack: list[tuple[str, int]] = []
    i = 0
    while i < n:
        ch = tex[i]
        if ch == "%" and (i == 0 or tex[i - 1] != "\\"):
            end = tex.find("\n", i)
            end = n if end == -1 else end
            mark(i, end)
            i = end
            continue
        if ch == "\\":
            command = re.match(r"\\([A-Za-z@]+)", tex[i:])
            if command is None:
                # A control symbol: \( and \[ open math, \) and \] close it.
                symbol = tex[i + 1] if i + 1 < n else ""
                if symbol in "([":
                    delimiter = "\\)" if symbol == "(" else "\\]"
                    end = tex.find(delimiter, i + 2)
                    end = n if end == -1 else end + len(delimiter)
                    mark(i, end)
                    i = end
                    continue
                i += 2
                continue
            name = command.group(1)
            i += command.end()
            if name in ("begin", "end"):
                argument = re.match(r"\s*\{([^{}]*)\}", tex[i:])
                if argument:
                    env = argument.group(1).strip()
                    i += argument.end()
                    if name == "begin":
                        stack.append((env, i))
                    elif stack and stack[-1][0] == env:
                        closed_env, start = stack.pop()
                        if closed_env in protected_envs:
                            mark(start, i)
            continue
        if ch == "$":
            delimiter = "$$" if tex.startswith("$$", i) else "$"
            end = tex.find(delimiter, i + len(delimiter))
            end = n if end == -1 else end + len(delimiter)
            mark(i, end)
            i = end
            continue
        i += 1
    return mask


def _is_masked(mask: bytearray, start: int, end: int) -> bool:
    return any(mask[position] for position in range(max(0, start), min(end, len(mask))))


# -- prose decimals --------------------------------------------------------


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left_positions = [
        text.rfind(delimiter, 0, start)
        for delimiter in (". ", "? ", "! ", ".\n", "\n\n")
    ]
    left = max(left_positions)
    sentence_start = 0 if left < 0 else left + 2
    right_positions = [
        position
        for position in (
            text.find(". ", end),
            text.find("? ", end),
            text.find("! ", end),
            text.find("\n\n", end),
        )
        if position >= 0
    ]
    sentence_end = min(right_positions) + 2 if right_positions else len(text)
    return sentence_start, sentence_end


def _cited_keys(sentence: str) -> list[str]:
    keys: list[str] = []
    for match in _CITATION.finditer(sentence):
        for key in match.group(1).split(","):
            key = key.strip()
            if key:
                keys.append(key)
    for match in _CITATION_NAME.finditer(sentence):
        keys.append(match.group(0))
    return keys


def prose_decimal_spans(
    tex: str,
    *,
    versions: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Every decimal in prose, with its sentence and citation context.

    This is the data the finalize pass needs to apply the Phase 1c rule: up to
    two targeted rewrites, then delete the sentence. "attributed" is True when
    the sentence carries a citation command or an Author (Year) mention; the
    retrieved-text check for those numbers is the citations track's job.
    """
    text = tex or ""
    mask = _protected_mask(text)
    spans: list[dict[str, Any]] = []
    for match in _PROSE_DECIMAL.finditer(text):
        start, end = match.start(), match.end()
        if _is_masked(mask, start, end):
            continue
        digits_start = start + 1 if text[start] in "-\u2212" else start
        if version_module.is_version_token(text, digits_start, end, versions):
            continue
        sentence_start, sentence_end = _sentence_bounds(text, start, end)
        sentence = text[sentence_start:sentence_end]
        citations = _cited_keys(sentence)
        spans.append(
            {
                "start": start,
                "end": end,
                "decimal": match.group(0),
                "line": _line_of(text, start),
                "sentence_start": sentence_start,
                "sentence_end": sentence_end,
                "sentence": " ".join(sentence.split())[:500],
                "cited": bool(citations),
                "citation_keys": citations,
            }
        )
    return spans


def prose_unkeyed_decimal_spans(
    tex: str,
    *,
    versions: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """prose_decimal_spans() restricted to decimals with no citation cue."""
    return [
        span
        for span in prose_decimal_spans(tex, versions=versions)
        if not span["cited"]
    ]


def _number_supported_by_cited_text(
    decimal: str, citation_keys: list[str], cited_texts: dict[str, str]
) -> bool:
    """Does any cited work's retrieved text contain this number?

    Compares the printed decimal with the forms a retrieved abstract can
    carry: 0.12, .12, 12%, 12 percent. Returns True when at least one cited
    work with retrieved text contains one of them.
    """
    variants = {decimal, decimal.lstrip("0"), decimal.rstrip("0").rstrip(".")}
    if decimal.startswith(("0.", ".", "\u2212", "-")):
        variants.add(decimal.lstrip("0.-"))
    for key in citation_keys:
        haystack = cited_texts.get(key)
        if not haystack:
            continue
        for variant in variants:
            if variant and variant in haystack:
                return True
    return False


# -- the audit -------------------------------------------------------------


#: Phase 1e §2.6: an integer-valued count printed with decimals in prose
#: ("2626.00 training rows", "a depth-2.00 decision tree", "682.00 students").
_PROSE_COUNT_DECIMAL = re.compile(
    r"(?<![A-Za-z0-9_.])(\d{1,3}(?:,\d{3})+|\d+)\.0+(?![0-9])"
)
_COUNT_NOUN = re.compile(
    r"(?i)\b(?:students?|rows?|cases?|observations?|participants?|respondents?|"
    r"records?|clusters?|schools?|teachers?|items?|cells?|features?|trees?|"
    r"groups?|folds?|depth|levels?|children|adolescents?|districts?|courses?|"
    r"predictors?|columns?|variables?|countries|samples?|subjects?|"
    r"individuals?|people|persons?)\b"
)
_STAT_CONTEXT = re.compile(
    r"(?i)\b(?:p|p-value|chi|\u03c7|chi-square|chi2|F|t|r|r2|R\u00b2|beta|"
    r"\u03b2|SE|SD|M|mean|median|coefficient|estimate|estimates|statistic|"
    r"AUC|AUROC|Brier|score|index|correlation|loading|loadings|proportion|"
    r"rate|share|SMD|RMSEA|CFI|TLI|SRMR|ICC|alpha|omega|CI|interval|"
    r"p-value|probability|likelihood|variance|slope|intercept)\b"
)


def _audit_prose_count_decimal(tex: str, mask: bytearray) -> list[dict[str, Any]]:
    """Integer-valued counts in prose printed as "N.00" (owner G5).

    A count is an integer with thousands separators.  A decimal ending in
    .00 is a count only when the context says so: either the integer part is
    at least 100, or a count noun is next to it, and no statistic marker sits
    in the same window (a mean, an F statistic or an AUC can legitimately be
    2.00, 120.00 or .00).
    """
    findings: list[dict[str, Any]] = []
    for match in _PROSE_COUNT_DECIMAL.finditer(tex):
        start, end = match.start(), match.end()
        if _is_masked(mask, start, end):
            continue
        integer = int(match.group(1).replace(",", ""))
        window = tex[max(0, start - 70): min(len(tex), end + 70)]
        if _STAT_CONTEXT.search(window):
            continue
        after = tex[end: min(len(tex), end + 80)]
        if integer < 100 and not _COUNT_NOUN.search(after):
            continue
        line = _line_of(tex, start)
        findings.append(
            _finding(
                "count_as_decimal",
                "paper.tex:" + str(line),
                match.group(0) + " | " + tex[max(0, start - 70): end + 70],
                detail=(
                    "an integer-valued count is printed with decimals ("
                    + match.group(0)
                    + "); counts render as integers with thousands separators"
                ),
                span={"start": start, "end": end},
            )
        )
    return findings


_PDF_COUNT_DECIMAL_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})*|\d+)\.00(?![\d])")


def _audit_pdf_count_decimals(
    pages: list[str], entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Q33 rule 3: the PDF text is scanned for "N.00" that is an integer count.

    The Phase 1e audit inspected paper.tex, but a count can be rendered as a
    decimal by numbers.tex and still be "clean" in the source, so the defect is
    only visible in the released PDF text. A token is a defect when its integer
    part matches an integer-valued number the run itself produced and no
    statistic marker sits in the same window (a mean of 120.00 is legitimate).
    """
    integer_values: set[int] = set()
    for entry in entries:
        rendered = str(entry.get("rendered") or "")
        value = entry.get("value")
        kind = str(entry.get("kind") or "")
        if kind == number_module.COUNT:
            try:
                integer_values.add(int(value))
            except (TypeError, ValueError):
                pass
            continue
        if isinstance(value, float) and float(value).is_integer():
            integer_values.add(int(value))
    if not integer_values:
        return []
    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for page_number, text in enumerate(pages or [], start=1):
        for match in _PDF_COUNT_DECIMAL_RE.finditer(text or ""):
            integer = int(match.group(1).replace(",", ""))
            if integer not in integer_values:
                continue
            start, end = match.start(), match.end()
            if (page_number, start) in seen:
                continue
            seen.add((page_number, start))
            sentence_start, sentence_end = _sentence_bounds(text or "", start, end)
            window = (text or "")[sentence_start:sentence_end]
            if _STAT_CONTEXT.search(window):
                continue
            after = (text or "")[end: min(len(text or ""), sentence_end + 1)]
            if integer < 100 and not _COUNT_NOUN.search(after):
                continue
            findings.append(
                _finding(
                    "count_as_decimal",
                    "paper.pdf p" + str(page_number),
                    match.group(0) + " | " + window.strip()[:160],
                    detail=(
                        "an integer-valued count is printed with decimals in the "
                        "released PDF (" + match.group(0) + "); counts render as "
                        "integers with thousands separators"
                    ),
                )
            )
    return findings


def _audit_prose_hyphens(tex: str, mask: bytearray) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for match in _HYPHEN_MINUS.finditer(tex):
        start, end = match.start(), match.end()
        if _is_masked(mask, start, end):
            continue
        line = _line_of(tex, start)
        findings.append(
            _finding(
                "hyphen_as_minus",
                "paper.tex:" + str(line),
                tex[max(0, start - 60): end + 40],
                detail=(
                    "an ASCII hyphen is used as a minus sign; a negative value "
                    "must carry a true minus (U+2212), never '-' before a digit"
                ),
                span={"start": start, "end": end},
            )
        )
    return findings


def _audit_prose_negative_zero(tex: str, mask: bytearray) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for match in _NEGATIVE_ZERO.finditer(tex):
        start, end = match.start(), match.end()
        if _is_masked(mask, start, end):
            continue
        line = _line_of(tex, start)
        findings.append(
            _finding(
                "negative_zero",
                "paper.tex:" + str(line),
                tex[max(0, start - 60): end + 60],
                detail=(
                    "a value rounded to zero is printed with a minus sign; it "
                    "must render as 0.00 (or .00), never -0.00"
                ),
                span={"start": start, "end": end},
            )
        )
    return findings


def _audit_protected_edits(tex: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for pattern in (_URL_ARG, _HREF_URL_ARG):
        for match in pattern.finditer(tex):
            value = match.group(1)
            if "\\" not in value:
                continue
            start = match.start(1)
            line = _line_of(tex, start)
            findings.append(
                _finding(
                    "protected_span_edit",
                    "paper.tex:" + str(line),
                    match.group(0),
                    detail=(
                        "an escaping/rewrite pass reached inside a URL; the "
                        "link is broken for the reader (F4). The URL argument "
                        "must be byte-identical"
                    ),
                    span={"start": match.start(), "end": match.end()},
                )
            )
    return findings


def _audit_tex_leading_zero(tex: str, mask: bytearray) -> list[dict[str, Any]]:
    """Literal bounded values typed with a leading zero in prose.

    numbers.tex entries are audited against results.json separately; this
    catches a literal "AUC = 0.76" the Writer typed instead of using a key.
    """
    findings: list[dict[str, Any]] = []
    for match in _BOUNDED_WORD.finditer(tex):
        number_start = match.end() - len(re.search(r"\b0\.\d+$", match.group(0)).group(0))
        if _is_masked(mask, number_start, match.end()):
            continue
        # A number attributed to a cited work carries that work's formatting;
        # the attribution rule (prose_decimal_spans + cited_texts) owns it.
        sentence_start, sentence_end = _sentence_bounds(tex, number_start, match.end())
        if _cited_keys(tex[sentence_start:sentence_end]):
            continue
        line = _line_of(tex, number_start)
        findings.append(
            _finding(
                "leading_zero_bounded",
                "paper.tex:" + str(line),
                match.group(0),
                detail=(
                    "a bounded statistic is printed with a leading zero; APA "
                    "writes .76, not 0.76"
                ),
                span={"start": number_start, "end": match.end()},
            )
        )
    return findings


def audit_tex(
    tex: str,
    *,
    versions: Optional[dict[str, Any]] = None,
    cited_texts: Optional[dict[str, str]] = None,
) -> list[dict[str, Any]]:
    """Audit one manuscript's prose (pure; no file I/O).

    Checks decimals in prose (F17/§2.2), ASCII minus signs (F6), negative zero
    (F6), mangled software versions (F1) and escaped URLs (F4). numbers.tex
    type checks need the artifacts and live in audit_numbers().
    """
    text = tex or ""
    manifest = versions or version_module.manifest()
    mask = _protected_mask(text)
    findings: list[dict[str, Any]] = []

    for span in prose_decimal_spans(text, versions=manifest):
        if span["cited"]:
            if cited_texts is not None and not _number_supported_by_cited_text(
                span["decimal"], span["citation_keys"], cited_texts
            ):
                findings.append(
                    _finding(
                        "prose_unkeyed_decimal",
                        "paper.tex:" + str(span["line"]),
                        span["sentence"],
                        detail=(
                            "the number is attributed to a cited work but does "
                            "not appear in that work's retrieved abstract or "
                            "full text; rewrite the sentence without it"
                        ),
                        span={"start": span["start"], "end": span["end"]},
                        sentence=span["sentence"],
                        attribution="unsupported",
                        citation_keys=span["citation_keys"],
                    )
                )
            continue
        findings.append(
            _finding(
                "prose_unkeyed_decimal",
                "paper.tex:" + str(span["line"]),
                span["sentence"],
                detail=(
                    "a decimal in prose is neither a \\val key nor a number "
                    "attributed to a cited work; it is checked against nothing"
                ),
                span={"start": span["start"], "end": span["end"]},
                sentence=span["sentence"],
                attribution="none",
            )
        )

    findings.extend(_audit_prose_hyphens(text, mask))
    findings.extend(_audit_prose_negative_zero(text, mask))
    findings.extend(_audit_prose_count_decimal(text, mask))
    findings.extend(_audit_protected_edits(text))
    findings.extend(_audit_tex_leading_zero(text, mask))

    for occurrence in version_module.find_mangled_versions(text, manifest):
        line = _line_of(text, occurrence["start"])
        findings.append(
            _finding(
                "version_mangled",
                "paper.tex:" + str(line),
                occurrence["snippet"],
                detail=(
                    "software version "
                    + occurrence["name"]
                    + " is printed as "
                    + occurrence["found"]
                    + ", not the manifest string "
                    + occurrence["expected"]
                    + " (F1)"
                ),
                span={"start": occurrence["start"], "end": occurrence["end"]},
                name=occurrence["name"],
                expected_version=occurrence["expected"],
                found_version=occurrence["found"],
            )
        )

    return _dedupe(findings)


def audit_bib(bib_text: str) -> list[dict[str, Any]]:
    """Escaping inside DOI/eprint/url bibliography fields (F4).

    sanitize_bib() must leave these fields byte-identical; an escaped
    underscore turns the Torsney DOI into a dead link.
    """
    findings: list[dict[str, Any]] = []
    field_pattern = re.compile(
        r"(?i)\b(doi|eprint|url)\s*=\s*\{([^{}]*)\}", re.DOTALL
    )
    for match in field_pattern.finditer(bib_text or ""):
        value = match.group(2)
        if "\\" not in value:
            continue
        line = _line_of(bib_text, match.start())
        findings.append(
            _finding(
                "protected_span_edit",
                "references.bib:" + str(line),
                match.group(0),
                detail=(
                    "an escaping pass reached inside a "
                    + match.group(1)
                    + " bibliography field; the DOI/URL no longer resolves (F4)"
                ),
                span={"start": match.start(2), "end": match.end(2)},
            )
        )
    return findings


def _dedupe(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for finding in findings:
        marker = (finding["code"], finding["where"], finding["snippet"])
        if marker in seen:
            continue
        seen.add(marker)
        unique.append(finding)
    return unique


# -- numbers.tex vs the artifact -------------------------------------------


def _parse_numbers_tex(numbers_tex: str) -> list[dict[str, Any]]:
    """(source, declared kind, rendered) for every entry numbers.tex defines."""
    entries: list[dict[str, Any]] = []
    pending: Optional[dict[str, Any]] = None
    for line_number, line in enumerate((numbers_tex or "").splitlines(), 1):
        comment = _NUMBER_ENTRY.match(line)
        if comment:
            pending = {
                "source": comment.group("source").strip(),
                "line": line_number,
            }
            continue
        macro = _MACRO_ENTRY.match(line)
        if macro and pending is not None:
            pending["key"] = macro.group("key")
            pending["rendered"] = macro.group("rendered")
            pending["numbers_line"] = line_number
            entries.append(pending)
            pending = None
    return entries


def _resolve_value(
    source: str,
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]],
) -> Optional[float]:
    parts = str(source or "").split(".")
    if not parts:
        return None
    if parts[0] == "results":
        node: Any = results
    elif parts[0] == "data_report":
        node = data_report
    else:
        return None
    for part in parts[1:]:
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    if isinstance(node, bool) or not isinstance(node, (int, float)):
        return None
    value = float(node)
    if not math.isfinite(value):
        return None
    return value


def _val_positions(tex: str) -> dict[str, list[int]]:
    """Every \\val{key} use in the manuscript, keyed to its char offsets."""
    positions: dict[str, list[int]] = {}
    for match in re.finditer(r"\\val\s*\{([^{}]*)\}", tex or ""):
        key = match.group(1).strip()
        positions.setdefault(key, []).append(match.start())
    return positions


def _pdf_page_texts(output_dir: str) -> list[str]:
    """Page texts of paper.pdf, for optional page attribution. Never fails."""
    pdf_path = os.path.join(output_dir, "paper.pdf")
    if not os.path.exists(pdf_path):
        return []
    try:
        from pypdf import PdfReader

        reader = PdfReader(pdf_path)
        return [
            " ".join((page.extract_text() or "").split()) for page in reader.pages
        ]
    except Exception:  # noqa: BLE001 - page attribution is optional
        return []


def _page_for(pages: list[str], needle: str) -> Optional[int]:
    """The PDF page containing a rendered fragment, or None.

    Best effort by design: a finding does not depend on page attribution, and
    a needle that crosses a line break in the PDF is still worth a second try
    at a shorter fragment.
    """
    needle = " ".join((needle or "").split())
    if len(needle) < 4 or not pages:
        return None
    candidates = [needle]
    for width in (120, 80, 50, 30):
        if len(needle) > width:
            middle = max(0, (len(needle) - width) // 2)
            candidates.append(needle[middle: middle + width])
    for candidate in candidates:
        if len(candidate) < 4:
            continue
        for index, page_text in enumerate(pages, 1):
            if candidate in page_text:
                return index
    return None


def _context_needle(
    tex: str,
    key: str,
    position: Optional[int],
    renderings: dict[str, str],
) -> str:
    """A short rendered fragment around a \\val use, for page attribution."""
    if position is None:
        return ""
    window = tex[max(0, position - 220): position + 220]
    for used_key, rendered in renderings.items():
        window = window.replace("\\val{" + used_key + "}", _plain(rendered))
    window = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}", r"\1", window)
    window = re.sub(r"\\([%&_#{}$])", r"\1", window)
    window = re.sub(r"\\[A-Za-z]+", "", window)
    window = window.replace("\\%", "%")
    window = " ".join(window.split())
    value = _plain(renderings.get(key, ""))
    if value and value in window:
        index = window.find(value)
        return window[max(0, index - 40): index + len(value) + 40]
    return window[:120]


_PDF_ESCAPED_URL = re.compile(
    r"(?i)(?:https?://|doi\.org/|10\.\d{4,9}/)[^\s]*\\_[^\s]*"
)


def _pdf_protected_edits(
    output_dir: str, pages: list[str]
) -> list[dict[str, Any]]:
    """A URL/DOI with an escaped underscore that survived into the PDF (F4).

    The .bib check catches the cause; this catches what the reader sees: the
    printed DOI and, when pypdf can read them, the link annotations.
    """
    findings: list[dict[str, Any]] = []
    for page_number, page_text in enumerate(pages, 1):
        for match in _PDF_ESCAPED_URL.finditer(page_text):
            findings.append(
                _finding(
                    "protected_span_edit",
                    "paper.pdf:" + str(page_number),
                    match.group(0),
                    detail=(
                        "an escaped underscore survives into the printed PDF; "
                        "the DOI/URL link is broken (F4)"
                    ),
                    page=page_number,
                )
            )
    pdf_path = os.path.join(output_dir, "paper.pdf")
    if os.path.exists(pdf_path):
        try:
            from pypdf import PdfReader

            reader = PdfReader(pdf_path)
            for page_number, page in enumerate(reader.pages, 1):
                for annotation in page.get("/Annots") or []:
                    try:
                        obj = annotation.get_object()
                        action = obj.get("/A")
                        uri = action.get("/URI") if action is not None else None
                    except Exception:  # noqa: BLE001 - malformed annotation
                        continue
                    if isinstance(uri, str) and "\\_" in uri:
                        findings.append(
                            _finding(
                                "protected_span_edit",
                                "paper.pdf:" + str(page_number),
                                uri,
                                detail=(
                                    "a link annotation URI contains an escaped "
                                    "underscore; the href is broken (F4)"
                                ),
                                page=page_number,
                            )
                        )
        except Exception:  # noqa: BLE001 - annotation scan is optional
            pass
    return findings


def _attach_missing_pages(
    findings: list[dict[str, Any]], tex: str, pages: list[str]
) -> None:
    """Best-effort PDF page for prose/version findings (optional metadata)."""
    if not pages:
        return
    for finding in findings:
        if finding.get("page"):
            continue
        if finding["code"] == "version_mangled":
            name = finding.get("name")
            found = finding.get("found_version")
            if name and found:
                finding["page"] = _page_for(pages, name + " " + found)
            continue
        if finding["code"] == "prose_unkeyed_decimal":
            sentence = finding.get("sentence") or finding.get("snippet") or ""
            sentence = re.sub(
                r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}", r"\1", sentence
            )
            sentence = re.sub(r"[\\{}]", "", sentence)
            for width in (90, 60, 40):
                if len(sentence) >= width:
                    page = _page_for(pages, sentence[:width])
                    if page:
                        finding["page"] = page
                        break


def audit_numbers(
    output_dir: str,
    *,
    results: Optional[dict[str, Any]] = None,
    data_report: Optional[dict[str, Any]] = None,
    tex: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    cited_texts: Optional[dict[str, str]] = None,
) -> list[dict[str, Any]]:
    """Audit a run's released numbers: numbers.tex, paper.tex and the .bib.

    results/data_report/tex may be passed by a caller that already loaded
    them; otherwise they are read from output_dir. config is accepted for the
    release track and currently unused. cited_texts maps citation key to the
    retrieved abstract/full text, so a number attributed to a cited work can
    be checked against that work (Phase 1d §2.2).
    """
    output_dir = str(output_dir)
    if tex is None:
        # A hand-cleaned fixture copy names its cleaned manuscript
        # paper_clean.tex; a production run directory has paper.tex only.
        for candidate in ("paper_clean.tex", "paper.tex"):
            path = os.path.join(output_dir, candidate)
            if os.path.exists(path):
                tex = _read_text(path)
                break
        else:
            tex = ""
    if results is None:
        results = _read_json(os.path.join(output_dir, "results.json"))
    if data_report is None:
        data_report = _read_json(os.path.join(output_dir, "data_report.json"))
    manifest = version_module.manifest(output_dir)

    findings: list[dict[str, Any]] = []
    findings.extend(audit_tex(tex, versions=manifest, cited_texts=cited_texts))

    bib_path = os.path.join(output_dir, "references.bib")
    if os.path.exists(bib_path):
        findings.extend(audit_bib(_read_text(bib_path)))

    numbers_tex = _read_text(os.path.join(output_dir, "numbers.tex"))
    entries = _parse_numbers_tex(numbers_tex)
    if not entries:
        return _ordered(findings)

    positions = _val_positions(tex)
    renderings = {entry["key"]: entry["rendered"] for entry in entries}
    pages = _pdf_page_texts(output_dir)
    findings.extend(_pdf_protected_edits(output_dir, pages))
    findings.extend(_audit_pdf_count_decimals(pages, entries))

    for entry in entries:
        source = entry["source"]
        rendered = entry["rendered"]
        key = entry.get("key", "")
        expected_kind = number_module.classify_with_context(source, results, data_report)
        value = _resolve_value(source, results, data_report)
        expected = (
            number_module._format(value, expected_kind) if value is not None else None
        )
        defects: list[tuple[str, str]] = []
        if expected is not None:
            if expected_kind in (
                number_module.BOUNDED,
                number_module.FIT,
                number_module.P_VALUE,
            ) and re.match(r"^0\.\d", rendered):
                defects.append(
                    (
                        "leading_zero_bounded",
                        "a bounded statistic is rendered with a leading zero; "
                        "it must inherit the estimate's bounded type and print "
                        "as " + _plain(expected),
                    )
                )
            elif expected_kind in (
                number_module.GENERAL,
                number_module.COUNT,
            ) and re.match(r"^-?\.\d", rendered):
                defects.append(
                    (
                        "leading_zero_missing",
                        "an unbounded statistic is rendered without a leading "
                        "zero; it must keep it and print as " + _plain(expected),
                    )
                )
            if expected_kind == number_module.COUNT and re.search(
                r"\d[.,]\d", rendered
            ):
                defects.append(
                    (
                        "count_as_decimal",
                        "a count is rendered as a decimal (e.g. 0.00); it must "
                        "be an integer with thousands separators",
                    )
                )
        if re.search(r"-(?=\d)", rendered):
            defects.append(
                (
                    "hyphen_as_minus",
                    "a negative value uses an ASCII hyphen; it must carry a "
                    "true minus sign (U+2212)",
                )
            )
        if re.match(r"^-?0?\.0+$", rendered or "") and rendered.startswith("-"):
            defects.append(
                (
                    "negative_zero",
                    "a value rounded to zero is printed with a minus sign; it "
                    "must render as 0.00 (or .00)",
                )
            )
        if not defects:
            continue

        snippet_base = key + " renders " + _plain(rendered)
        if expected is not None:
            snippet_base += " (expected " + _plain(expected) + ")"
        occurrences = positions.get(key, [])
        if not occurrences:
            for code, detail in defects:
                findings.append(
                    _finding(
                        code,
                        "numbers.tex:" + str(entry.get("numbers_line", entry["line"])),
                        snippet_base,
                        detail=detail,
                        key=key,
                        expected=expected,
                        observed=rendered,
                    )
                )
            continue
        for position in occurrences:
            needle = _context_needle(tex, key, position, renderings)
            page = _page_for(pages, needle)
            snippet = needle if len(needle) >= 8 else snippet_base
            for code, detail in defects:
                findings.append(
                    _finding(
                        code,
                        "paper.tex:" + str(_line_of(tex, position)),
                        snippet,
                        detail=detail,
                        page=page,
                        key=key,
                        expected=expected,
                        observed=rendered,
                    )
                )

    _attach_missing_pages(findings, tex, pages)
    return _ordered(findings)


def _ordered(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order = {code: index for index, code in enumerate(CODE_ORDER)}
    return sorted(
        _dedupe(findings),
        key=lambda finding: (
            order.get(finding["code"], len(order)),
            finding.get("page") or 0,
            finding["where"],
            finding["snippet"],
        ),
    )


def audit_numbers_report(
    output_dir: str,
    *,
    results: Optional[dict[str, Any]] = None,
    data_report: Optional[dict[str, Any]] = None,
    tex: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    cited_texts: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """audit_numbers() plus counts/ok, for a caller that wants one dict."""
    findings = audit_numbers(
        output_dir,
        results=results,
        data_report=data_report,
        tex=tex,
        config=config,
        cited_texts=cited_texts,
    )
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding["code"]] = counts.get(finding["code"], 0) + 1
    return {
        "findings": findings,
        "counts": counts,
        "ok": not findings,
        "codes": sorted(counts),
    }


def audit_numbers_findings(
    output_dir: str,
    *,
    results: Optional[dict[str, Any]] = None,
    data_report: Optional[dict[str, Any]] = None,
    tex: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    cited_texts: Optional[dict[str, str]] = None,
) -> list[dict[str, Any]]:
    """List form of audit_numbers(), kept as a stable alias."""
    return audit_numbers(
        output_dir,
        results=results,
        data_report=data_report,
        tex=tex,
        config=config,
        cited_texts=cited_texts,
    )
