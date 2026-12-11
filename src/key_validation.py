"""Writer key discipline: validate every returned section against its keys.

§2.1.5 of the Phase 1c brief. The Writer used to receive one global inventory
and nothing checked the sections it returned. A key that was not in the
inventory -- or was in results.json but hidden by the 240-key cap -- reached
the compile, which printed it as text.

Rules implemented here, in the approved order:

1. a section that cites an unknown key gets up to two targeted rewrites,
   with the allowed-key list in the prompt;
2. if an unknown key remains, the sentence carrying it is deleted and the
   deletion is logged (review_packet.md);
3. if that sentence is in the abstract or states a primary result, the run
   fails closed: the caller records unknown_value_in_primary_claim.

Nothing here invents a number or a key.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

VAL_USE = re.compile(r"\\val\s*\{([^{}]*)\}")
_SPAN_COMMANDS = re.compile(
    r"\\(val|ref|eqref|autoref|label|cite|citep|citet|parencite|textcite|"
    r"cref|Cref|input|include)\*?(?:\[[^\]]*\])?\{[^{}]*\}"
)
_ABBREVIATIONS = ("e.g.", "i.e.", "et al.", "vs.", "cf.", "Dr.", "No.", "Fig.",
                  "Table.", "U.S.", "U.K.", "approx.")
_GEN_SENTENCE_STARTERS = frozenset({
    "We", "They", "It", "The", "This", "These", "Those", "Our", "Their",
    "In", "On", "At", "For", "Under", "Across", "Within", "Because",
    "Although", "While", "When", "However", "Moreover", "Furthermore",
    "Therefore", "Thus", "Next", "First", "Second", "Third", "Finally",
    "All", "Both", "Each", "Every", "No", "None", "Estimates",
})
_GEN_SURVEY_COHORT = re.compile(
    r"\b(?:(?:wave|grade|round|cycle|cohort)[-\s~]*\d+"
    r"|\d+(?:st|nd|rd|th)(?:-+|\s+|\s*\\textendash(?:\{\})?\s*)"
    r"(?:grade|wave|round|cycle)(?:s|r|rs)?)\b",
    re.IGNORECASE,
)
_ABSTRACT_WAVE_OR_CI = re.compile(
    r"(?:\$\s*)?\b(?:90|95|99|80)\s*(?:\\?%|percent\b)(?:\s*\$)?[-\s~]*"
    r"(?:CI\b|CIs\b|confidence\s+intervals?\b|credible\s+intervals?\b)"
    r"|\b(?:wave|grade|round|cycle)[-\s~]*\d+\b"
    r"|(?:\$\s*)?\bp\s*(?:<|\\lt\b)\s*0?\.(?:05|01|001)\b(?:\s*\$)?",
    re.IGNORECASE,
)
_ABSTRACT_RULE_CUTOFF_RE = re.compile(
    r"\b(?:flag(?:ging|ged)?|cut-?offs?|thresholds?|criteria|criterion)\b"
    r"(?:[^.?!\n]|\.(?=\d)){0,120}?"
    r"(?:at\s+least|at\s+most|>=|<=|\$\s*\\(?:geq|leq)\s*\$|\\(?:geq|leq)\b)"
    r"\s*(?P<cut>0?\.\d+)"
    r"(?:[^.?!\n]{0,45}?"
    r"(?:at\s+least|at\s+most|>=|<=|\$\s*\\(?:geq|leq)\s*\$|\\(?:geq|leq)\b)"
    r"\s*(?P<cut2>0?\.\d+))?",
    re.IGNORECASE,
)
_PRIMARY = re.compile(
    r"\b(primary|main|headline|central|key finding|we find|we show|"
    r"best[- ]model|best[- ]performing|incremental|treatment effect|"
    r"causal effect|estimate)\b",
    re.IGNORECASE,
)


@dataclass
class Validation:
    unknown: list[str] = field(default_factory=list)
    bare_numerals: list[str] = field(default_factory=list)
    caveat_missing: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unknown and not self.bare_numerals and not self.caveat_missing

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "unknown": self.unknown,
            "bare_numerals": self.bare_numerals,
            "caveat_missing": self.caveat_missing,
        }


def val_keys(tex: str) -> list[str]:
    return [m.group(1).strip() for m in VAL_USE.finditer(tex or "")]


def unknown_keys(tex: str, allowed: Iterable[str]) -> list[str]:
    allowed_set = set(allowed)
    found = [k for k in val_keys(tex) if k not in allowed_set]
    return sorted(set(found))


def _sentence_spans(tex: str) -> list[tuple[int, int]]:
    """A conservative sentence splitter for LaTeX prose.

    Tracks brace depth and math mode so a period inside a math span or a
    citation key does not end a sentence. Abbreviation periods are ignored.
    """
    from src import registry_resolver as _rr_kv

    active_gen = _rr_kv.active() is not None
    spans: list[tuple[int, int]] = []
    start = 0
    depth = 0
    math = False
    i = 0
    n = len(tex or "")
    while i < n:
        ch = tex[i]
        if ch == "\\" and i + 1 < n:
            match = re.match(r"\\([A-Za-z@]+)", tex[i:])
            if match:
                i += match.end()
                continue
            i += 2
            continue
        if ch == "$" and (i == 0 or tex[i - 1] != "\\"):
            math = not math
            i += 1
            continue
        if not math:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            elif ch in ".?!" and depth == 0:
                j = i + 1
                while j < n and tex[j] in "\"'":
                    j += 1
                if j < n and tex[j].isspace():
                    tail = tex[max(start, i - 12):j]
                    if active_gen:
                        tail_clean = tail.rstrip("\"'").lower()
                        matched_abbr = next(
                            (
                                a_lc
                                for a_lc in (a.lower() for a in _ABBREVIATIONS)
                                if tail_clean.endswith(a_lc)
                                and (
                                    len(tail_clean) == len(a_lc)
                                    or not tail_clean[-len(a_lc) - 1].isalpha()
                                )
                            ),
                            None,
                        )
                        is_abbr = matched_abbr is not None
                        if is_abbr:
                            rest = tex[j:].lstrip()
                            if j > i + 1 and rest[:1].isupper():
                                is_abbr = False
                            elif matched_abbr in ("u.s.", "u.k.") and j == i + 1:
                                m_nxt = re.match(r"([A-Za-z]+)\b", rest)
                                if m_nxt and m_nxt.group(1) in _GEN_SENTENCE_STARTERS:
                                    is_abbr = False
                        if not is_abbr:
                            spans.append((start, j))
                            start = j
                    elif not any(tail.lower().endswith(a) for a in _ABBREVIATIONS):
                        spans.append((start, j))
                        start = j
        i += 1
    if start < n:
        spans.append((start, n))
    return spans


def sentence_containing(tex: str, position: int) -> tuple[int, int, str]:
    for start, end in _sentence_spans(tex):
        if start <= position < end:
            return start, end, tex[start:end]
    return 0, len(tex), tex


def is_primary(sentence: str, *, abstract: bool = False) -> bool:
    if abstract:
        return True
    return bool(_PRIMARY.search(sentence or ""))


def caveat_present(sentence: str) -> bool:
    return bool(
        re.search(r"unvalidated|not validated|pseudo-?school|pseudo-?cluster|"
                  r"reconstruct", sentence or "", re.IGNORECASE)
    )


_CITE_LIKE = re.compile(r"\\(?:cite|parencite|textcite|ref|label)\s*\{[^{}]*\}")
#: Dataset names are names, not results: HSLS:09, ELS:2002, PISA 2022.
_DATASET_NAME = re.compile(r"\b[A-Z]{2,}[:-]?\s?\d{2,4}\b")
_BARE_NUMERAL = re.compile(r"(?<![A-Za-z0-9])[0-9][0-9,.]*")
_TEXT_SCRIPT = re.compile(r"\\text(?:super|sub)script\s*\{")


def _blank(chars: list[str], start: int, end: int) -> None:
    for index in range(max(start, 0), min(end, len(chars))):
        if chars[index] != "\n":
            chars[index] = " "


def _group_end(text: str, opening: int, limit: int) -> int:
    """The index just past the brace group that opens at ``opening``, or -1."""
    depth = 0
    index = opening
    while index < limit:
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return -1


def _closing(text: str, start: int, closer: str) -> int:
    """The first unescaped ``closer`` at or after ``start``, or -1."""
    index = start
    while index < len(text):
        if text[index] == "\\":
            if closer.startswith("\\") and text.startswith(closer, index):
                return index
            index += 2
            continue
        if text.startswith(closer, index):
            return index
        index += 1
    return -1


def _math_spans(text: str) -> list[tuple[int, int]]:
    """The inside of each math span: $...$, $$...$$, \\(...\\), \\[...\\] and
    \\ensuremath{...}. An escaped \\$ opens nothing; an unclosed span is not
    math."""
    spans: list[tuple[int, int]] = []
    index = 0
    size = len(text)
    while index < size:
        char = text[index]
        if char == "\\":
            if text.startswith("\\(", index) or text.startswith("\\[", index):
                closer = "\\)" if text[index + 1] == "(" else "\\]"
                end = _closing(text, index + 2, closer)
                if end >= 0:
                    spans.append((index + 2, end))
                    index = end + 2
                    continue
                index += 2
                continue
            if text.startswith("\\ensuremath", index):
                brace = index + len("\\ensuremath")
                while brace < size and text[brace] == " ":
                    brace += 1
                if brace < size and text[brace] == "{":
                    end = _group_end(text, brace, size)
                    if end > 0:
                        spans.append((brace + 1, end - 1))
                        index = end
                        continue
                index = brace
                continue
            index += 2  # an escaped character (\$, \%, \\) or a command's first letter
            continue
        if char == "$":
            width = 2 if text.startswith("$$", index) else 1
            end = _closing(text, index + width, "$" * width)
            if end >= 0:
                spans.append((index + width, end))
                index = end + width
                continue
            index += width
            continue
        index += 1
    return spans


def _is_notation(content: str) -> bool:
    """A script that holds at most one digit or letter is notation (the 2 of
    R^2, the 1 of beta_1, the -3 of 10^{-3}); a longer one may be a study
    number (F_{2, 1450}, t_{412}, e^{0.45}) and still counts (batch 47 after
    its diff review)."""
    return sum(char.isalnum() for char in content) <= 1


def _blank_scripts(text: str, chars: list[str], start: int, end: int) -> None:
    """Inside one math span, blank each sub- and superscript that is notation:
    ^ or _ with one character, or with one brace group holding at most one
    digit or letter. An unclosed group blanks only its ^ or _, so it hides
    nothing after it. Nothing else in the span is touched."""
    index = start
    while index < end:
        char = text[index]
        if char == "\\":
            index += 2  # \_ and \^ are not scripts; a command is not a number
            continue
        if char in "^_":
            argument = index + 1
            while argument < end and text[argument] in " \t":
                argument += 1
            if argument < end and text[argument] == "{":
                close = _group_end(text, argument, end)
                if close < 0:
                    _blank(chars, index, index + 1)
                    index += 1
                    continue
                if _is_notation(text[argument + 1: close - 1]):
                    _blank(chars, index, close)
                    index = close
                else:
                    index = argument + 1  # read inside the group: its own scripts
                continue
            stop = min(argument + 1, end)
            _blank(chars, index, stop)
            index = stop
            continue
        index += 1


def _abstract_scan(tex: str, *, notation: bool) -> str:
    text = tex or ""
    chars = list(text)
    for pattern in (VAL_USE, _CITE_LIKE):
        for match in pattern.finditer(text):
            _blank(chars, match.start(), match.end())
    if notation:
        for match in _TEXT_SCRIPT.finditer(text):
            end = _group_end(text, match.end() - 1, len(text))
            if end < 0:
                _blank(chars, match.start(), match.end())  # the command only
            elif _is_notation(text[match.end(): end - 1]):
                _blank(chars, match.start(), end)
        for start, end in _math_spans(text):
            _blank_scripts(text, chars, start, end)
    masked = "".join(chars)
    chars = list(masked)
    for match in _DATASET_NAME.finditer(masked):
        _blank(chars, match.start(), match.end())
    for match in _ABSTRACT_WAVE_OR_CI.finditer(masked):
        _blank(chars, match.start(), match.end())
    post_wave = "".join(chars)
    for match in _ABSTRACT_RULE_CUTOFF_RE.finditer(post_wave):
        if match.group("cut") is not None:
            _blank(chars, match.start("cut"), match.end("cut"))
        if match.group("cut2") is not None:
            _blank(chars, match.start("cut2"), match.end("cut2"))
    from src import registry_resolver as _rr_kv_abs

    if _rr_kv_abs.active() is not None:
        for match in _GEN_SURVEY_COHORT.finditer(masked):
            _blank(chars, match.start(), match.end())
    return "".join(chars)


def abstract_scan_text(tex: str) -> str:
    """The abstract as its bare-numeral check reads it, character for character.

    Every \\val, citation, reference and label is blanked, and so is every
    dataset name. Phase 1j batch 47 (class B, what a check masks): notation is
    read as notation. \\textsuperscript{...} and \\textsubscript{...} are
    blanked, and inside $...$, $$...$$, \\(...\\), \\[...\\] and
    \\ensuremath{...} the sub- and superscripts are (^ or _ with one character
    or one brace group), so the "2" of $\\Delta R^2$ is not a typed numeral (in
    round 110 it deleted the abstract's DIF sentence). After the batch's diff
    review, only a script that holds at most one digit or letter is blanked:
    $F_{2, 1450}$, $t_{412}$ and $e^{0.45}$ still count, and an unclosed group
    hides nothing after it. Narrower than
    numbers.abstract_bare_numeral_findings on purpose: a number typed anywhere
    else inside math ($p = .03$, $N = 412$) still counts. The text keeps every
    position, so a token found in it is found at the same place in the
    abstract (the Writer deletes by it).
    """
    return _abstract_scan(tex, notation=True)


def notation_numerals(tex: str) -> list[str]:
    """The numerals of the abstract that the check reads as notation (batch 47):
    each is a numeral without the notation mask and blank with it. For the
    run's record only."""
    plain = _abstract_scan(tex, notation=False)
    masked = _abstract_scan(tex, notation=True)
    return [
        match.group(0)
        for match in _BARE_NUMERAL.finditer(plain)
        if not masked[match.start(): match.end()].strip()
    ]


def validate_section(
    tex: str,
    allowed: Iterable[str],
    *,
    abstract: bool = False,
    icc_keys: Iterable[str] = (),
) -> Validation:
    allowed_set = set(allowed)
    result = Validation(unknown=unknown_keys(tex, allowed_set))
    if abstract:
        # Years are names, not results; everything else must be a key.
        stripped = abstract_scan_text(tex or "")
        bare = _BARE_NUMERAL.findall(stripped)
        result.bare_numerals = [
            token
            for token in bare
            if not re.fullmatch(r"(?:19|20)\d{2}", token.rstrip(".,"))
        ]
    icc_set = set(icc_keys)
    if icc_set:
        for match in VAL_USE.finditer(tex or ""):
            if match.group(1).strip() not in icc_set:
                continue
            _, _, sentence = sentence_containing(tex or "", match.start())
            if not caveat_present(sentence):
                result.caveat_missing.append(match.group(0))
        result.caveat_missing = sorted(set(result.caveat_missing))
    return result


def delete_unknown_sentences(
    tex: str, allowed: Iterable[str]
) -> tuple[str, list[dict[str, Any]]]:
    """Remove every sentence that still cites an unknown key.

    Deletion is deliberate and recorded: the claim goes with the sentence,
    because keeping the claim while removing its number is the same defect
    in a different costume.
    """
    allowed_set = set(allowed)
    deleted: list[dict[str, Any]] = []
    while True:
        match = next(
            (m for m in VAL_USE.finditer(tex) if m.group(1).strip() not in allowed_set),
            None,
        )
        if match is None:
            break
        start, end, sentence = sentence_containing(tex, match.start())
        removed = tex[start:end]
        tex = tex[:start] + tex[end:]
        tex = re.sub(r"\n{3,}", "\n\n", tex)
        deleted.append(
            {
                "key": match.group(1).strip(),
                "sentence": " ".join(removed.split())[:500],
            }
        )
        if len(deleted) > 50:
            break
    return tex, deleted


def rewrite_prompt(
    *,
    section: str,
    tex: str,
    allowed: Iterable[str],
    problems: Iterable[str],
    abstract: bool = False,
) -> str:
    """The targeted rewrite prompt: allowed keys, the draft, the problems, the brief.

    Phase 1j WP-T T1 ordering (src/prompt_layout.py): the reference list that
    is constant across attempts at this section comes first, then the draft
    section, then the problems (the critique), then the instruction last. Two
    attempts at the same section therefore share the allowed-key list and the
    draft prefix; the instruction that changes (the problems) stays in the
    tail. Same information as before T1, only the order changes.
    """
    from src import prompt_layout

    allowed_list = "\n".join(f"- {key}" for key in sorted(set(allowed)))
    problem_list = "\n".join(f"- {p}" for p in problems)
    return prompt_layout.compose_blocks(
        "Allowed keys (only these may appear inside \\val{...}):\n" + allowed_list,
        "Section:\n" + tex,
        "Problems:\n" + problem_list,
        f"You are revising one section of a LaTeX manuscript ({section}).\n\n"
        "The section above cites number keys that do not exist. Rewrite ONLY "
        "the sentences that carry them so that every claim is supported by a "
        "key from the allowed list, or remove the claim. Do not add a number "
        "that is not a key. Do not change any other sentence. Return the "
        "complete section LaTeX and nothing else: no preamble, no code fence, "
        "no commentary."
        + (
            "\n\nThe section is the ABSTRACT: every numeral in it must be a key "
            "(a four-digit year is allowed)."
            if abstract
            else ""
        ),
    )


def protected_signature(tex: str, allowed: Iterable[str] = ()) -> tuple[list[str], list[str]]:
    """(non-value spans, allowed-value spans) -- what a rewrite may not touch."""
    allowed_set = set(allowed)
    non_value: list[str] = []
    allowed_vals: list[str] = []
    for match in _SPAN_COMMANDS.finditer(tex or ""):
        span = match.group(0)
        if match.group(1) == "val":
            key = VAL_USE.search(span)
            if key and key.group(1).strip() in allowed_set:
                allowed_vals.append(span)
            continue
        non_value.append(span)
    return non_value, allowed_vals
