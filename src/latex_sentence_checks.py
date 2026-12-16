"""Phase 1j WP2: sentence-start checks on the LaTeX sentence structure.

MS_SENTENCE_LOWERCASE_START fired on PDF text before 1j. pdftotext breaks a
sentence at every line wrap, page break and float, so the check reported
fragments such as a continuation line as "sentences" and could not be made
blocking. This module reads the manuscript the Writer and the steps after it
produced (paper.tex), splits it with the same LaTeX sentence splitter the
citation code uses (src/citations.sentence_spans: brace depth, math mode and
abbreviations tracked; comments and the preamble masked), and inspects the
first visible word of every sentence.

The fingerprint it looks for is the deleted-citing-author defect: a step after
the Writer removed a narrative citation (\\textcite{...}) that was the
sentence's subject and left its verb ("show with New York City administrative
data that ..."). A sentence whose first visible word is lower-case and not an
abbreviation or a particle before a name is reported.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from src.citations import analyzed_tex, sentence_spans

CODE = "MS_SENTENCE_LOWERCASE_START"

#: Lower-case words that may legitimately open a sentence span: abbreviation
#: pieces the splitter can leave at a span start, and statistics written in
#: lower case. Same list as the PDF check (src/manuscript_checks.py) plus the
#: statistic letters a methods sentence can open with inside math-free prose.
LOWER_START_EXEMPT: frozenset[str] = frozenset(
    {
        "et", "al", "e", "g", "i", "vs", "cf", "p", "pp", "fig", "figs", "no",
        "nos", "vol", "ch", "sec", "eq", "eqs", "ref", "refs", "dr", "mr", "ms",
        "mrs", "prof", "st", "jr", "sr", "u", "s", "d", "c", "approx", "ca",
        "n", "r", "t", "z", "df", "k", "x", "y",
    }
)

#: Surname particles that are written lower-case at the start of a citation.
_NAME_PARTICLES: frozenset[str] = frozenset(
    {
        "van", "von", "de", "da", "di", "del", "della", "der", "den", "du", "la",
        "le", "dos", "das", "do", "ten", "ter", "bin", "ibn", "al", "el", "mac",
    }
)

#: Clause-continuation words that legitimately follow an embedded quoted
#: question or exclamation in the middle of one sentence, e.g.:
#:   These models answer the question ``who will enroll?'' but they do not ...
#: Reporting verbs (e.g. "found", "show") are deliberately excluded so a
#: deleted citing author after a quoted sentence is still reported.
_QUOTED_QUESTION_CONTINUATIONS: frozenset[str] = frozenset(
    {
        "but", "and", "or", "yet", "so", "while", "whereas", "rather", "not",
        "which", "that", "instead", "when", "before", "after", "although",
        "though", "because", "as", "than", "nor",
    }
)
_QUOTED_QUESTION_END_RE = re.compile(r"[?!](?:''|\"|\u2019|\u201d)\s*$")
_OPEN_QUOTE_RE = re.compile(r"``|\"|\u2018|\u201c")

#: Commands whose whole argument is structure, never the start of prose.
_SKIP_WITH_ARG = re.compile(
    r"\\(?:section|subsection|subsubsection|paragraph|subparagraph|label|begin|end|"
    r"caption|vspace|hspace|addvspace|phantomsection|addcontentsline|bibliography|"
    r"bibliographystyle|printbibliography|includegraphics|input|include|maketitle|"
    r"title|shorttitle|author|affiliation|keywords|abstract)\*?"
    r"(?:\[[^\]]*\])*(?:\{[^{}]*\})*"
)
#: Commands with no argument that may precede prose.
_SKIP_BARE = re.compile(
    r"\\(?:noindent|indent|centering|par|smallskip|medskip|bigskip|newpage|clearpage|"
    r"item|footnotesize|small|normalsize|raggedright|raggedleft)\b\*?(?:\[[^\]]*\])?"
)
#: Formatting wrappers whose argument IS the start of the prose.
_WRAPPER_OPEN = re.compile(r"\\(?:textit|emph|textbf|textsc|textrm|textsf|underline|mbox)\{")
#: A citation command opening a sentence: its printed author name is capitalised.
_CITE_OPEN = re.compile(
    r"\\(?:[Tt]extcite|[Cc]ite[a-z]*|[Pp]arencite|[Aa]utocite|[Cc]iteauthor|[Cc]iteyear|nocite)\*?"
    r"(?:\[[^\]]*\])*\{"
)
_WORD = re.compile(r"[A-Za-z][A-Za-z\-']*")


def _first_visible(masked: str, start: int, end: int) -> tuple[Optional[str], int, str]:
    """(kind, offset, word) for the first visible token of a sentence span.

    kind is "word" (a plain word), "cite" (a citation command), "number"
    (a numeral, \\val macro or math), "other" (anything else that cannot be a
    deleted subject), or None for an empty span.
    """
    i = start
    while i < end:
        ch = masked[i]
        if ch.isspace() or ch in "{}~":
            i += 1
            continue
        if ch == "\\":
            for pattern in (_SKIP_WITH_ARG, _SKIP_BARE):
                match = pattern.match(masked, i)
                if match and match.end() > i:
                    i = match.end()
                    break
            else:
                wrapper = _WRAPPER_OPEN.match(masked, i)
                if wrapper:
                    i = wrapper.end()
                    continue
                if _CITE_OPEN.match(masked, i):
                    return "cite", i, ""
                if re.match(r"\\val\b|\\num\b|\\SI\b|\\ref\b|\\autoref\b|\\cref\b|\\Cref\b|\\pageref\b", masked[i:]):
                    return "number", i, ""
                # Any other command (\LaTeX, \textsuperscript, a symbol macro)
                # is not a lower-case word.
                return "other", i, ""
            continue
        if ch == "$" or ch.isdigit() or ch in ".,;:()[]-\u2212":
            return "number" if (ch == "$" or ch.isdigit()) else "other", i, ""
        word = _WORD.match(masked, i)
        if word:
            return "word", i, word.group(0)
        return "other", i, ""
    return None, end, ""


#: Braced arguments that hold running prose: their sentences are checked like
#: body sentences. (The ho_pred r3 abstract opened a sentence with "the
#: XGBoost (best model), XGBoost, reached ..."; the splitter never split the
#: abstract because it sits inside \abstract{...}.)
_PROSE_CONTAINERS = re.compile(r"\\(?:abstract|footnote)\*?\s*\{")


def _closing_brace(text: str, open_at: int) -> int:
    """Offset of the brace that closes the one at open_at, or -1."""
    depth = 0
    i = open_at
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _unwrap_prose_containers(text: str) -> str:
    """The text with each prose container's command and braces blanked.

    Offsets are preserved (every removed character becomes a space), so a
    sentence found in the result points at the same characters in paper.tex.
    """
    chars = list(text)
    for match in _PROSE_CONTAINERS.finditer(text):
        open_at = match.end() - 1
        close_at = _closing_brace(text, open_at)
        if close_at < 0:
            continue
        for index in range(match.start(), match.end()):
            chars[index] = " "
        chars[close_at] = " "
    return "".join(chars)


def _preamble_abstracts(text: str) -> list[tuple[int, int]]:
    r"""Inner spans of \abstract{...} commands that sit before \begin{document}.

    The apa7 class takes the abstract in the preamble, which the sentence
    splitter masks as LaTeX syntax; those abstracts are scanned on their own.
    """
    body = text.find("\\begin{document}")
    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"\\abstract\*?\s*\{", text):
        if body >= 0 and match.start() > body:
            continue
        close_at = _closing_brace(text, match.end() - 1)
        if close_at > match.end():
            spans.append((match.end(), close_at))
    return spans


def lowercase_sentence_starts(tex: Optional[str]) -> list[dict[str, Any]]:
    """Every sentence of the manuscript prose whose first visible word is lower-case.

    Each finding carries the code, the offset of the word in paper.tex, the
    word, and a one-line snippet of the sentence. The body, footnotes and the
    abstract (also when the class takes it in the preamble) are read as running
    prose; other braced arguments (captions, table cells) are not split by the
    splitter and are not reported on their own.
    """
    raw = tex or ""
    if not raw.strip():
        return []
    findings = _scan(_unwrap_prose_containers(raw))
    prefix = "\\begin{document}\n"
    for start, end in _preamble_abstracts(raw):
        for finding in _scan(prefix + raw[start:end]):
            finding["offset"] = finding["offset"] - len(prefix) + start
            finding["where"] = "abstract"
            findings.append(finding)
    return sorted(findings, key=lambda item: item["offset"])


def _scan(text: str) -> list[dict[str, Any]]:
    """Findings for the sentences of one document text (offsets into text)."""
    if not text.strip():
        return []
    masked = analyzed_tex(text)
    body = masked.find("\\begin{document}")
    findings: list[dict[str, Any]] = []
    prev_start, prev_end = -1, -1
    for start, end in sentence_spans(text):
        if body >= 0 and end <= body:
            prev_start, prev_end = start, end
            continue
        kind, offset, word = _first_visible(masked, start, end)
        if kind != "word" or not word[:1].islower():
            prev_start, prev_end = start, end
            continue
        head = re.split(r"[^A-Za-z]+", word)[0].lower()
        if head in LOWER_START_EXEMPT:
            prev_start, prev_end = start, end
            continue
        # A surname particle before a capitalised surname ("van Buuren (2018)
        # shows", "da Silva et al.") opens a sentence with a lower-case letter
        # by design. Only real particles count: "used Monte Carlo" is a verb.
        if head in _NAME_PARTICLES and re.match(
            r"[a-z]+\s+(?:(?:der|den|la|le|los|las)\s+)?[A-Z][a-z]+", masked[offset: offset + 40]
        ):
            prev_start, prev_end = start, end
            continue
        # An embedded quoted question/exclamation mid-sentence (e.g.,
        # "answer the question ``who will enroll?'' but they do not ...")
        # splits after `?''`, leaving a legitimate lowercase continuation word.
        if (
            head in _QUOTED_QUESTION_CONTINUATIONS
            and prev_start >= 0
            and "\n\n" not in text[prev_end:offset]
            and _QUOTED_QUESTION_END_RE.search(masked[prev_start:prev_end])
            and _OPEN_QUOTE_RE.search(masked[prev_start:prev_end])
        ):
            prev_start, prev_end = start, end
            continue
        sentence = " ".join(text[offset:end].split())
        findings.append(
            {
                "code": CODE,
                "severity": "error",
                "word": head,
                "offset": offset,
                "message": (
                    "sentence begins with the lower-case word "
                    + repr(head)
                    + " in the LaTeX source; a citation token was probably deleted"
                ),
                "snippet": sentence[:240],
            }
        )
        prev_start, prev_end = start, end
    return findings
