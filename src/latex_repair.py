"""LaTeX hygiene: escape what is text, compile, repair, compile again.

Phase 1 shipped manuscripts with "Missing $ inserted" at F1SCH_ID (a dataset
variable) in six places, "Misplaced alignment tab character &", lavaan syntax
improvised into math, and 20-32 overfull boxes. INV_LATEX_COMPILE_ERROR and
INV_UNESCAPED_LATEX_SPECIAL both fired and nothing did anything: the errors
were reported, and the PDF was written anyway, with the rest of each paragraph
set as math italic and running off the page.

This module is the part that acts:

1. escape      - a character scanner (not a regex) escapes _ & % # in text
                 mode, leaving math, verbatim and the arguments of commands
                 that own their syntax alone;
2. parse       - read pdflatex's log for "!" errors and the l.<n> line that
                 produced them;
3. repair      - apply the deterministic fix for each reported line, recompile,
                 and repeat; if errors remain, ONE model repair limited to
                 those lines, then give up and say so;
4. report      - errors before, errors after, rounds, and whether the document
                 is clean. The release policy reads the last of these.

A repair that silently rewrites the manuscript is worse than the error, so
every change is counted and logged, and the file that was compiled is kept as
paper.tex.orig-latex the first time anything is rewritten.
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

#: Environments whose body is verbatim: no escaping inside.
#: thebibliography is here for a different reason (Phase 1d §2.2): the
#: bibliography is generated from verified metadata, and no escaping or
#: rewrite step may touch it. An escaped & or _ in an entry is a defect the
#: reader sees, not a repair.
_VERBATIM_ENVS = (
    "verbatim",
    "Verbatim",
    "lstlisting",
    "minted",
    "alltt",
    "thebibliography",
)

#: Bibliography commands whose whole invocation (optional arguments included)
#: is a protected span. \printbibliography reads references.bib; a rewrite
#: inside its optional arguments changes what is printed.
_PROTECTED_BIB_COMMANDS = ("printbibliography", "addbibresource", "bibliography", "bibliographystyle")

#: Commands whose argument is a URL or DOI: hyperref owns the syntax, so the
#: argument is byte-identical through every pass. A repaired
#: https://doi.org/10.33009/fsop\_jpss137190 is a broken link (Phase 1d §2.2).
_PROTECTED_URL_COMMANDS = ("url", "href", "doi", "path")

#: Environments whose body is the bibliography: same rule as _VERBATIM_ENVS.
_BIBLIOGRAPHY_ENVS = ("thebibliography",)

#: Environments whose body is mathematical notation: never escape `_`, `&`, `^` inside.
_MATH_ENVS = (
    "equation",
    "equation*",
    "align",
    "align*",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "eqnarray",
    "eqnarray*",
    "flalign",
    "flalign*",
    "alignat",
    "alignat*",
    "math",
    "displaymath",
)

#: Environments where & is a column separator, not a literal ampersand.
_TABULAR_ENVS = (
    "tabular",
    "tabularx",
    "tabulary",
    "longtable",
    "array",
    "matrix",
    "pmatrix",
    "bmatrix",
    "vmatrix",
    "cases",
    "align",
    "aligned",
    "gathered",
    "split",
)

#: Commands whose argument is taken verbatim (no escaping inside).
_VERBATIM_ARG_COMMANDS = (
    "varname",
    "url",
    "path",
    "label",
    "ref",
    "eqref",
    "cite",
    "citep",
    "citet",
    "parencite",
    "textcite",
    "input",
    "include",
    "includegraphics",
    "addbibresource",
    "bibliographystyle",
    "bibliography",
    "begin",
    "end",
    "documentclass",
    "usepackage",
    "newcommand",
    "renewcommand",
    "providecommand",
    "val",
    # Phase 1d §2.2: the URL hyperlink is byte-identical through rewrite
    # passes. escape_specials() handles \href specially so that only its URL
    # argument is frozen and its link text is still escaped as prose.
    "href",
    # The bibliography is generated from verified metadata; its optional
    # arguments are not prose.
    "printbibliography",
)

#: Commands whose argument is a KEY or a FILE PATH. Phase 1c makes these
#: immutable: no repair, rewrite or escaping step may change one byte inside
#: them. The Phase 1b defect was exactly this class -- \val{data_report...}
#: became text, and a model repair that "fixed" the line unwrapped the key.
#: Phase 1d adds the URL commands: a link with an escaped underscore is broken.
_PROTECTED_KEY_COMMANDS = (
    "val",
    "ref",
    "eqref",
    "autoref",
    "label",
    "cite",
    "citep",
    "citet",
    "parencite",
    "textcite",
    "cref",
    "Cref",
    "input",
    "include",
    "url",
)


def _balanced_end(tex: str, start: int, open_ch: str, close_ch: str) -> int:
    """Index just past the balanced group starting at start."""
    depth = 0
    i = start
    n = len(tex)
    while i < n:
        ch = tex[i]
        if ch == "\\":
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _optional_and_brace_end(tex: str, start: int) -> int:
    """Index just past whitespace, optional [...] arguments and one {...}."""
    i = start
    n = len(tex)
    while i < n and tex[i] in " \t\n":
        i += 1
    while i < n and tex[i] == "[":
        i = _balanced_end(tex, i, "[", "]")
        while i < n and tex[i] in " \t\n":
            i += 1
    if i < n and tex[i] == "{":
        return _balanced_end(tex, i, "{", "}")
    return i


def protected_spans(tex: str) -> list[tuple[int, int, str]]:
    r"""Every protected command and its argument(s), as (start, end, text).

    The span covers the command name, any star and optional arguments, and
    the balanced braced argument. \cite[see][p.~3]{a,b} is one span.

    Phase 1d also protects, as one span:

    * \url{...} and the URL argument of \href{url}{text} (the link text
      stays ordinary prose, so it can still be escaped);
    * doi/eprint/url bibliography entries are handled in sanitize_bib();
    * a whole thebibliography environment and every \printbibliography
      invocation.
    """
    spans: list[tuple[int, int, str]] = []
    i = 0
    n = len(tex or "")
    while i < n:
        if tex[i] != "\\":
            i += 1
            continue
        match = re.match(r"\\([A-Za-z@]+)(\*?)", tex[i:])
        if not match:
            i += 2
            continue
        name = match.group(1)

        # A bibliography environment is one protected region: no repair may
        # rewrite a reference the reader sees.
        if name == "begin":
            env_match = re.match(r"\s*\{([^{}]*)\}", tex[i + match.end():])
            env = env_match.group(1).strip() if env_match else ""
            if env in _BIBLIOGRAPHY_ENVS:
                end_marker = "\\end{" + env + "}"
                close = tex.find(end_marker, i + match.end())
                end = n if close == -1 else close + len(end_marker)
                spans.append((i, end, tex[i:end]))
                i = end
                continue

        if name in _PROTECTED_BIB_COMMANDS:
            end = _optional_and_brace_end(tex, i + match.end())
            spans.append((i, end, tex[i:end]))
            i = end
            continue

        if name == "href":
            # Only the URL argument is frozen; the link text remains prose.
            end = _optional_and_brace_end(tex, i + match.end())
            spans.append((i, end, tex[i:end]))
            i = end
            continue

        if name not in _PROTECTED_KEY_COMMANDS:
            i += match.end()
            continue
        j = i + match.end()
        while j < n and tex[j] in " \t\n":
            j += 1
        while j < n and tex[j] == "[":
            j = _balanced_end(tex, j, "[", "]")
            while j < n and tex[j] in " \t\n":
                j += 1
        if j < n and tex[j] == "{":
            end = _balanced_end(tex, j, "{", "}")
            spans.append((i, end, tex[i:end]))
            i = end
        else:
            i = j
    return spans


def protected_span_texts(tex: str) -> list[str]:
    """The protected spans in order; two documents are span-identical iff equal."""
    return [text for _, _, text in protected_spans(tex)]


def _escape_outside_spans(line: str, char: str) -> str:
    """Escape char on one line, never inside a protected span."""
    spans = protected_spans(line)
    out: list[str] = []
    cursor = 0
    for start, end, text in spans:
        out.append(_escape_chars_in_text(line[cursor:start], char))
        out.append(text)
        cursor = end
    out.append(_escape_chars_in_text(line[cursor:], char))
    return "".join(out)


def _escape_chars_in_text(text: str, char: str) -> str:
    if char == "_":
        return re.sub(r"(?<!\\)_", r"\\_", text)
    if char == "&":
        return re.sub(r"(?<!\\)&", r"\\&", text)
    if char == "#":
        return re.sub(r"(?<!\\)#", r"\\#", text)
    return text


#: Phase 1h section 3 (J4): non-ASCII symbols the Writer prompts print raw.
#:
#: The 1g inspection cell died with eight "Unicode character \u0394 (U+0394)"
#: errors at paper.tex:494: the escape pass mapped only _ & # and the Writer
#: copied \u0394 (and >=, <=, the minus sign) straight out of its own prompt
#: (agent_prompts/writer_psychometrics.yaml).  Mapping here is in TEXT mode
#: only: math, verbatim, comments and protected command arguments are already
#: skipped by the scanner, so the replacement cannot end up inside a $...$ span.
#: Typographic characters that TeX's utf8 inputenc already handles are declared
#: in the paper template instead (templates/paper_template_journal.tex); the
#: test checks that every non-ASCII character in the Writer prompts is either
#: in this table or declared there.
_UNICODE_SYMBOLS: dict[str, str] = {
    "\u0394": r"\ensuremath{\Delta}",          # Greek capital delta
    "\u0393": r"\ensuremath{\Gamma}",          # Greek capital gamma
    "\u03b1": r"\ensuremath{\alpha}",          # alpha
    "\u03b2": r"\ensuremath{\beta}",           # beta
    "\u03c4": r"\ensuremath{\tau}",            # tau
    "\u03bc": r"\ensuremath{\mu}",             # mu
    "\u03c0": r"\ensuremath{\pi}",             # pi
    "\u03c9": r"\ensuremath{\omega}",          # omega
    "\u2265": r"\ensuremath{\geq}",            # greater-than-or-equal
    "\u2264": r"\ensuremath{\leq}",            # less-than-or-equal
    "\u2260": r"\ensuremath{\neq}",            # not equal
    "\u2212": r"\ensuremath{-}",                # minus sign
    "\u00b1": r"\ensuremath{\pm}",             # plus-minus
    "\u00d7": r"\ensuremath{\times}",          # multiplication sign
    "\u00b2": r"\ensuremath{^2}",               # superscript two
    "\u2192": r"\ensuremath{\rightarrow}",     # right arrow
    "\u2190": r"\ensuremath{\leftarrow}",      # left arrow
    "\u2194": r"\ensuremath{\leftrightarrow}", # left-right arrow
    "\u2248": r"\ensuremath{\approx}",         # approximately
    "\u2208": r"\ensuremath{\in}",             # element of
    "\u221e": r"\ensuremath{\infty}",          # infinity
    "\u2261": r"\ensuremath{\equiv}",          # equivalent
    "\u2286": r"\ensuremath{\subseteq}",       # subset or equal
    # Phase 1h round-1 F8: a round-1 cell failed to compile because biblatex
    # rendered a cited author as "Nguyễn" with U+1EC5. The escape pass maps it
    # when it appears in paper.tex; the template declaration below covers the
    # biblatex-rendered occurrence, which no paper.tex pass can reach.
    "\u1ec5": r"\~{\^e}",                    # e with circumflex and tilde
    "\u2606": r"\ensuremath{\star}",         # white star (retrieved titles/notes)
    "\u2605": r"\ensuremath{\star}",         # black star
}

#: Characters the paper template declares with \DeclareUnicodeCharacter:
#: typographic punctuation utf8 inputenc maps for T1 already, declared so the
#: document does not depend on that mapping.
#:
#: Phase 1h round-1 F8: the recorded round-1 references.bib (generated from
#: verified literature metadata) carries accented author names and titles
#: (Ngueyn U+1EC5, Turkish g-breve/dotless-i/S-cedilla, French/Portuguese
#: accents, U+2010 hyphen). biblatex prints them into the manuscript, which
#: paper.tex escaping cannot reach, so every character seen in a recorded
#: refs.bib is declared here; U+1EC5 is also mapped in _UNICODE_SYMBOLS.
DECLARED_UNICODE_TEMPLATE_CHARS: tuple[str, ...] = (
    "\u2014", "\u2013", "\u00a7", "\u00b7", "\u2026", "\u2018", "\u2019", "\u201c", "\u201d",
    "\u00c1", "\u00c9", "\u00d6", "\u00dc", "\u00e1", "\u00e3", "\u00e7", "\u00ed",
    "\u00f1", "\u00f4", "\u00fc", "\u011f", "\u0131", "\u015e", "\u015f", "\u1ec5",
    "\u2010",
)


#: Commands that define a macro: all their arguments are syntax, not text.
_DEFINITION_COMMANDS = (
    "newcommand",
    "renewcommand",
    "providecommand",
    "DeclareMathOperator",
    "newenvironment",
    "renewenvironment",
    "def",
)

#: Commands whose argument already holds a variable name verbatim.
_NO_WRAP_ARG_COMMANDS = _VERBATIM_ARG_COMMANDS + (
    "texttt",
    "textbf",
    "textit",
    "emph",
    "code",
)

_PDFLATEX_ERROR = re.compile(r"^!\s*(?P<message>.*)$")


@dataclass
class EscapeReport:
    replacements: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.replacements.values())

    def to_dict(self) -> dict[str, Any]:
        return {"total": self.total, "by_character": dict(self.replacements)}


def escape_specials(tex: str) -> tuple[str, EscapeReport]:
    """Escape text-mode LaTeX specials, leaving math and verbatim alone.

    A character scanner rather than a regex: the failure mode this prevents is
    a variable name inside texttt, where a regex aimed at "text" either escapes
    nothing (because it is inside braces) or escapes the backslashes it just
    wrote.
    """
    out: list[str] = []
    report = EscapeReport()
    i = 0
    n = len(tex)
    math_mode = False
    env_stack: list[str] = []
    comment = False

    def emit_escape(char: str) -> None:
        report.replacements[char] = report.replacements.get(char, 0) + 1
        out.append("\\" + char)

    while i < n:
        ch = tex[i]

        if comment:
            out.append(ch)
            if ch == "\n":
                comment = False
            i += 1
            continue

        if ch == "%" and (i == 0 or tex[i - 1] != "\\"):
            # An unescaped '%' immediately following \val{...} with prose still on the
            # same line (e.g., "\val{results.meta.confidence_level}% level, ...") is a
            # literal percent sign, NOT a comment; leaving it unescaped comments out the
            # rest of the line (including \abstract{...}'s closing brace!).
            if not math_mode and i > 0 and tex[i - 1] == "}":
                line_end = tex.find("\n", i)
                rest = tex[i + 1 : (n if line_end == -1 else line_end)]
                if rest.strip() and re.search(r"\\val\{[^{}]+\}$", tex[max(0, i - 160) : i]):
                    emit_escape("%")
                    i += 1
                    continue
            out.append(ch)
            comment = True
            i += 1
            continue

        if tex.startswith("\\[", i):
            math_mode = True
            out.append("\\[")
            i += 2
            continue
        if tex.startswith("\\]", i):
            math_mode = False
            out.append("\\]")
            i += 2
            continue
        if tex.startswith("\\(", i):
            math_mode = True
            out.append("\\(")
            i += 2
            continue
        if tex.startswith("\\)", i):
            math_mode = False
            out.append("\\)")
            i += 2
            continue

        if ch == "$" and (i == 0 or tex[i - 1] != "\\"):
            if i + 1 < n and tex[i + 1] == "$":
                math_mode = not math_mode
                out.append("$$")
                i += 2
                continue
            math_mode = not math_mode
            out.append(ch)
            i += 1
            continue

        if ch == "\\":
            match = re.match(r"\\([A-Za-z@]+)", tex[i:])
            if not match:
                out.append(tex[i:i + 2])
                i += 2
                continue
            name = match.group(1)
            out.append("\\" + name)
            i += 1 + len(name)

            if name == "verb":
                if i < n:
                    delim = tex[i]
                    end = tex.find(delim, i + 1)
                    end = n if end == -1 else end + 1
                    out.append(tex[i:end])
                    i = end
                continue

            if name in ("begin", "end"):
                arg_match = re.match(r"\s*\{([^{}]*)\}", tex[i:])
                if arg_match:
                    env = arg_match.group(1).strip()
                    out.append(tex[i: i + arg_match.end()])
                    i += arg_match.end()
                    if name == "begin":
                        env_stack.append(env)
                    elif env_stack and env in env_stack:
                        env_stack.remove(env)
                continue

            if name == "href":
                # Phase 1d §2.2: freeze the URL argument only. The link text
                # is prose and is escaped by the normal scanner below.
                j = i
                while j < n and tex[j] in " \t":
                    out.append(tex[j])
                    j += 1
                while j < n and tex[j] == "[":
                    end = _balanced_end(tex, j, "[", "]")
                    out.append(tex[j:end])
                    j = end
                if j < n and tex[j] == "{":
                    end = _balanced_end(tex, j, "{", "}")
                    out.append(tex[j:end])
                    i = end
                continue

            if name in _DEFINITION_COMMANDS:
                # \newcommand{\x}[2]{#1 ... #2}: every argument, including
                # the parameter tokens, is syntax. Escaping #1 here is what
                # turned a clean manuscript into a TeX capacity blow-up.
                j = i
                while j < n and tex[j] in " \t":
                    out.append(tex[j])
                    j += 1
                while j < n and tex[j] in "[{":
                    open_ch = tex[j]
                    close_ch = "]" if open_ch == "[" else "}"
                    depth = 0
                    start = j
                    while j < n:
                        if tex[j] == open_ch and (j == 0 or tex[j - 1] != "\\"):
                            depth += 1
                        elif tex[j] == close_ch and (j == 0 or tex[j - 1] != "\\"):
                            depth -= 1
                            if depth == 0:
                                j += 1
                                break
                        j += 1
                    out.append(tex[start:j])
                    while j < n and tex[j] in " \t":
                        out.append(tex[j])
                        j += 1
                i = j
                continue

            if name in _VERBATIM_ARG_COMMANDS:
                j = i
                while j < n and tex[j] in " \t":
                    out.append(tex[j])
                    j += 1
                while j < n and tex[j] == "[":
                    close = tex.find("]", j)
                    if close == -1:
                        break
                    out.append(tex[j: close + 1])
                    j = close + 1
                if j < n and tex[j] == "{":
                    depth = 0
                    start = j
                    while j < n:
                        if tex[j] == "{" and (j == 0 or tex[j - 1] != "\\"):
                            depth += 1
                        elif tex[j] == "}" and (j == 0 or tex[j - 1] != "\\"):
                            depth -= 1
                            if depth == 0:
                                j += 1
                                break
                        j += 1
                    out.append(tex[start:j])
                    i = j
                continue
            continue

        inside_verbatim = any(
            env in _VERBATIM_ENVS or env in _BIBLIOGRAPHY_ENVS or env in _MATH_ENVS
            for env in env_stack
        )
        inside_tabular = any(env in _TABULAR_ENVS for env in env_stack)

        if inside_verbatim or math_mode:
            out.append(ch)
            i += 1
            continue

        if ch == "_":
            emit_escape("_")
        elif ch == "&":
            if inside_tabular:
                out.append(ch)
            else:
                emit_escape("&")
        elif ch == "#":
            emit_escape("#")
        elif ch in _UNICODE_SYMBOLS:
            # Phase 1h section 3 (J4): a symbol copied out of the Writer's own
            # prompt must never reach pdflatex raw.
            report.replacements[ch] = report.replacements.get(ch, 0) + 1
            out.append(_UNICODE_SYMBOLS[ch])
        else:
            out.append(ch)
        i += 1

    return "".join(out), report


def repair_corrupted_math_underscores(tex: str) -> str:
    r"""Deterministically repair accidental `\_` tokens inside LaTeX math spans (`L3` shield).

    Preserves `\_` inside `\text{...}`, `\texttt{...}`, `\textrm{...}`, `\textbf{...}`,
    `\textit{...}`, `\varname{...}`, and `\code{...}`, while restoring subscript `_`
    across `equation(*)`, `align(*)`, `gather(*)`, `multline(*)`, `eqnarray(*)`,
    `\[...\]`, `\(...\)`, `$$...$$`, and `$...$` (wrapping multi-letter bare tokens
    like `N\_pop` -> `N_{\mathrm{pop}}`).
    """
    text_box_re = re.compile(
        r"\\(?:text|textrm|textbf|textit|texttt|varname|code|mbox)\{[^{}]*\}"
    )

    def _clean_math_body(body: str) -> str:
        stashed: list[str] = []

        def _stash(m: re.Match[str]) -> str:
            stashed.append(m.group(0))
            return f"@@MTEXT_{len(stashed) - 1}@@"

        masked = text_box_re.sub(_stash, body)
        # Convert `X\_word` (>=2 letters without braces) -> `X_{\mathrm{word}}`
        masked = re.sub(r"([A-Za-z0-9\}\)])\\\_([A-Za-z]{2,})\b", r"\1_{\\mathrm{\2}}", masked)
        # Convert remaining `\_` -> `_`
        masked = masked.replace(r"\_", "_")
        for idx, orig in enumerate(stashed):
            masked = masked.replace(f"@@MTEXT_{idx}@@", orig)
        return masked

    out = re.sub(
        r"(\\begin\{(?:equation|align|gather|multline|eqnarray|flalign)\*?\})(.*?)(\\end\{(?:equation|align|gather|multline|eqnarray|flalign)\*?\})",
        lambda m: m.group(1) + _clean_math_body(m.group(2)) + m.group(3),
        tex,
        flags=re.DOTALL,
    )
    out = re.sub(
        r"(\\\[)(.*?)(\\\])",
        lambda m: m.group(1) + _clean_math_body(m.group(2)) + m.group(3),
        out,
        flags=re.DOTALL,
    )
    out = re.sub(
        r"(\\\()(.*?)(\\\))",
        lambda m: m.group(1) + _clean_math_body(m.group(2)) + m.group(3),
        out,
        flags=re.DOTALL,
    )
    out = re.sub(
        r"(\$\$)(.+?)(\$\$)",
        lambda m: "$$" + _clean_math_body(m.group(2)) + "$$",
        out,
        flags=re.DOTALL,
    )
    out = re.sub(
        r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)",
        lambda m: "$" + _clean_math_body(m.group(1)) + "$",
        out,
    )
    return out


def wrap_variable_names(tex: str, variables: list[str], limit: int = 400) -> tuple[str, int]:
    r"""Wrap bare dataset variable names in \varname{...} (Phase 1b §3.1).

    The Writer is told to write \varname{F1SCH_ID}; a language model forgets.
    This is the deterministic backstop: a known variable name appearing as a
    whole word in text is wrapped, so the underscore can never reach TeX as a
    subscript. Names inside an existing \varname{}, 	exttt{}, label{}, math
    or a comment are left alone.
    """
    if not variables:
        return tex, 0
    names = sorted({v for v in variables if v}, key=len, reverse=True)[:limit]
    pattern = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, names)) + r")(?![A-Za-z0-9_])")
    out: list[str] = []
    i = 0
    n = len(tex)
    math_mode = False
    comment = False
    wrapped = 0
    env_stack: list[str] = []
    while i < n:
        ch = tex[i]
        if comment:
            out.append(ch)
            if ch == "\n":
                comment = False
            i += 1
            continue
        if ch == "%" and (i == 0 or tex[i - 1] != "\\"):
            out.append(ch)
            comment = True
            i += 1
            continue
        if ch == "$" and (i == 0 or tex[i - 1] != "\\"):
            math_mode = not math_mode
            out.append(ch)
            i += 1
            continue
        if ch == "\\":
            match = re.match(r"\\([A-Za-z@]+)", tex[i:])
            if match:
                name = match.group(1)
                if name in ("begin", "end"):
                    arg = re.match(r"\s*\{([^{}]*)\}", tex[i + 1 + len(name):])
                    if arg:
                        env = arg.group(1)
                        if name == "begin":
                            env_stack.append(env)
                        elif env in env_stack:
                            env_stack.remove(env)
                if name == "href":
                    # Phase 1d §2.2: the URL argument is frozen; link text is
                    # prose and variable names in it may still be wrapped.
                    j = i + 1 + len(name)
                    out.append(tex[i:j])
                    while j < n and tex[j] in " \t":
                        out.append(tex[j])
                        j += 1
                    while j < n and tex[j] == "[":
                        end = _balanced_end(tex, j, "[", "]")
                        out.append(tex[j:end])
                        j = end
                    if j < n and tex[j] == "{":
                        end = _balanced_end(tex, j, "{", "}")
                        out.append(tex[j:end])
                        i = end
                    else:
                        i = j
                    continue
                if name in _NO_WRAP_ARG_COMMANDS or name in _DEFINITION_COMMANDS:
                    # copy the command and its argument(s) untouched
                    j = i + 1 + len(name)
                    out.append(tex[i:j])
                    while j < n and tex[j] in " \t":
                        out.append(tex[j])
                        j += 1
                    while j < n and tex[j] in "[{":
                        open_ch, close_ch = tex[j], "]" if tex[j] == "[" else "}"
                        depth, start = 0, j
                        while j < n:
                            if tex[j] == open_ch and (j == 0 or tex[j - 1] != "\\"):
                                depth += 1
                            elif tex[j] == close_ch and (j == 0 or tex[j - 1] != "\\"):
                                depth -= 1
                                if depth == 0:
                                    j += 1
                                    break
                            j += 1
                        out.append(tex[start:j])
                    i = j
                    continue
                out.append(tex[i:i + 1 + len(name)])
                i += 1 + len(name)
                continue
            out.append(tex[i:i + 2])
            i += 2
            continue
        inside_verbatim = any(env in _VERBATIM_ENVS for env in env_stack)
        if not math_mode and not inside_verbatim:
            match = pattern.match(tex, i)
            if match:
                out.append("\\varname{" + match.group(1) + "}")
                wrapped += 1
                i = match.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out), wrapped


#: Commands whose braced argument is a KEY: never contains a backslash.
_KEY_COMMANDS = (
    # \val{...} takes a results path: the Writer escapes its underscores like
    # any other text, and \csname cannot hold a control sequence, so the key
    # must be unescaped before the lookup. This was 70 of 70 "unknown number
    # key" compile errors in the first Phase 1b paper.
    "val",
    "ref",
    "eqref",
    "autoref",
    "label",
    "cite",
    "citep",
    "citet",
    "parencite",
    "textcite",
    "cref",
    "Cref",
)


def normalize_keys(tex: str) -> tuple[str, int]:
    r"""Unescape specials inside reference keys (Phase 1b §3).

    The Writer escapes underscores everywhere, including inside keys:
    \ref{tab:model\_comparison} against a label tab:model_comparison. That
    both breaks the compile -- hyperref builds \csname r@...\endcsname from
    the argument, and a control sequence cannot contain one -- and makes the
    cross-reference resolve to nothing. A key never contains a backslash, so
    removing the escapes is safe.
    """
    fixed = 0

    def _clean(match: "re.Match[str]") -> str:
        nonlocal fixed
        command, key = match.group("cmd"), match.group(2)
        if "\\" not in key:
            return match.group(0)
        cleaned = re.sub(r"\\([_&%#])", r"\1", key)
        if cleaned != key:
            fixed += 1
        return "\\" + command + "{" + cleaned + "}"

    pattern = re.compile(
        r"\\(?P<cmd>" + "|".join(_KEY_COMMANDS) + r")\*?\{([^{}]*)\}"
    )
    cleaned = pattern.sub(_clean, tex)
    return cleaned, fixed


_REF_RE = re.compile(r"\\ref\s*\{([^{}]*)\}")
_LABEL_RE = re.compile(r"\\label\s*\{([^{}]*)\}")


def _document_labels(tex: str, output_dir: str) -> set[str]:
    import pathlib

    labels = set(_LABEL_RE.findall(tex or ""))
    try:
        tables_dir = pathlib.Path(output_dir) / "tables"
        if tables_dir.is_dir():
            for path in tables_dir.glob("*.tex"):
                labels |= set(_LABEL_RE.findall(path.read_text(errors="replace")))
    except OSError:
        pass
    return labels


_DISPLAY_PLACEHOLDER_RE = re.compile(r"\[\[(FIGURE|TABLE):([^\]]+)\]\]")


def planned_display_labels(
    tex: str,
    spec: Optional[dict] = None,
    *,
    results: Optional[dict] = None,
) -> list[str]:
    """The labels the assembler will place, before it has placed them.

    Phase 1j batch 41. At the Writer stage the paper holds only the display
    placeholders ([[FIGURE:<id>]], [[TABLE:<id>]], ids as the Writer escaped
    them); finalize's step 04 replaces them with the floats and their labels
    (fig:<id>, tab:<id>), and places every display the spec requires even
    without a placeholder. 489 sentences in 66 recorded runs were deleted at
    the Writer stage for a ref to such a label; 449 of those labels are in
    the final paper.
    """
    not_est_ids: set[str] = set()
    if isinstance(results, dict):
        try:
            from src.itr_contract import contract_not_estimable

            not_est_ids = {str(k) for k in contract_not_estimable(results)}
        except Exception:  # noqa: BLE001
            not_est_ids = set()
    labels: set[str] = set()
    for kind, identifier in _DISPLAY_PLACEHOLDER_RE.findall(tex or ""):
        identifier = re.sub(r"\\([_%&#$])", r"\1", identifier).strip().replace(" ", "")
        if identifier and identifier not in not_est_ids:
            labels.add(("fig:" if kind == "FIGURE" else "tab:") + identifier)
    if isinstance(spec, dict):
        try:
            from src.figure_contract import required_displays_for

            for item in required_displays_for(spec) or []:
                if not isinstance(item, dict):
                    continue
                identifier = str(item.get("id") or "").strip()
                if identifier in not_est_ids:
                    continue
                kind = str(item.get("kind") or item.get("type") or "").lower()
                if identifier and kind in ("figure", "table"):
                    labels.add(("fig:" if kind == "figure" else "tab:") + identifier)
        except Exception:  # noqa: BLE001 - the placeholders alone still count
            pass
    return sorted(labels)


def writer_stage_reference_view(repair: "RepairResult", tex: str) -> dict[str, Any]:
    """Which of a Writer-stage compile's reference problems are only refs to
    displays the assembler will place (Phase 1j batch 41).

    Returns {"pending": [...], "unresolved": [refs that are not pending],
    "integrity_only_pending": bool}. The PDF check cannot name what prints
    "??", so its failure is set aside only when every undefined reference it
    names is pending, it names no undefined citation, no raw key, no unknown
    number key and no extraction error, and the "??" are no more than the
    pending refs in the text.
    """
    pending = set(getattr(repair, "pending_display_refs", None) or [])
    unresolved = [ref for ref in (repair.unresolved_references or []) if ref not in pending]
    integrity = repair.pdf_integrity or {}
    only_pending = False
    if pending and integrity and not integrity.get("ok", True) and integrity.get("pdf_found", True):
        names = set(integrity.get("undefined_references") or [])
        occurrences = sum((tex or "").count("\\ref{" + label + "}") for label in pending)
        only_pending = (
            names <= pending
            and not integrity.get("undefined_citations")
            and not integrity.get("raw_key_occurrences")
            and not integrity.get("unknown_number_key")
            and not integrity.get("text_extraction_error")
            and int(integrity.get("placeholder_refs") or 0) <= occurrences
        )
    return {"pending": sorted(pending), "unresolved": unresolved, "integrity_only_pending": only_pending}


def prune_unresolved_refs(
    tex: str, output_dir: str, *, log_fn=None, pending_labels=()
) -> tuple[str, list[dict[str, Any]]]:
    """Canonicalise refs to existing labels and delete unsupported claims.

    §2.1.8: a \ref that resolves to nothing prints "??" and, until Phase 1c,
    was only a warning. The Writer receives the generated table labels but
    still writes tab:model_comparison where the label is tab:model_comparison
    (or vice versa). Canonicalising an existing label is safe; a ref to a
    label that does not exist is an unsupported claim, so its sentence is
    deleted and recorded, exactly like an unknown-key sentence.
    """
    from src.key_validation import sentence_containing

    # Phase 1j batch 41: at the Writer stage, a ref to a display the
    # assembler will place (pending_labels) is resolved, not deleted; the
    # final compile, after the assembler, prunes what is still missing.
    pending = set(pending_labels or ())
    labels = _document_labels(tex, output_dir) | pending
    hyphen_map = {label.replace("-", "_"): label for label in labels}
    underscore_map = {label.replace("_", "-"): label for label in labels}

    def _canonical(match: "re.Match[str]") -> str:
        key = match.group(1).strip()
        if key in labels:
            return match.group(0)
        if key in hyphen_map:
            return "\\ref{" + hyphen_map[key] + "}"
        if key in underscore_map:
            return "\\ref{" + underscore_map[key] + "}"
        return match.group(0)

    tex = _REF_RE.sub(_canonical, tex)
    deleted: list[dict[str, Any]] = []
    guard = 0
    while guard < 30:
        guard += 1
        labels = _document_labels(tex, output_dir) | pending
        missing = [
            (m.group(1).strip(), m.start())
            for m in _REF_RE.finditer(tex)
            if m.group(1).strip() not in labels
        ]
        if not missing:
            break
        key, position = missing[0]
        # A prose sentence, not a brace-depth parse: the preamble and
        # commented template text leave the depth non-zero for the whole
        # document, so sentence_containing() returns the preamble.
        left = max(
            tex.rfind("\n\n", 0, position),
            tex.rfind(". ", 0, position),
            tex.rfind("? ", 0, position),
            tex.rfind("! ", 0, position),
        )
        start = 0 if left < 0 else left + 2
        rights = [
            index
            for index in (
                tex.find(". ", position),
                tex.find("? ", position),
                tex.find("! ", position),
                tex.find("\n\n", position),
            )
            if index >= 0
        ]
        end = (min(rights) + 2) if rights else len(tex)
        sentence = tex[start:end]
        if "\\section" in sentence or "\\subsection" in sentence:
            # Do not delete a heading; remove only the ref token.
            tex = tex[:position] + tex[position:].replace(
                "\\ref{" + key + "}", "", 1
            )
            continue
        tex = tex[:start] + tex[end:]
        tex = re.sub(r"\n{3,}", "\n\n", tex)
        deleted.append(
            {
                "key": key,
                "sentence": " ".join(sentence.split())[:500],
                "reason": "unresolved reference (label does not exist)",
            }
        )
        if log_fn is not None:
            log_fn(f"Deleted a sentence with unresolved reference {key}")
    return tex, deleted


#: BibTeX fields whose value is a URL/DOI: the value must survive byte for
#: byte. hyperref and biblatex typeset these; an escaped underscore is a
#: broken link. Phase 1d §2.2: the p1j paper linked to
#: https://doi.org/10.33009/fsop\_jpss137190 instead of ...fsop_jpss137190.
_BIB_URL_FIELDS = frozenset(
    {"doi", "eprint", "url", "file", "howpublished", "urldate", "doi-url"}
)

#: Fields where an escaped "_" is meaningful (an underscore in a title is a
#: literal), while "&" and "%" still break the compile and are escaped.
_BIB_UNDERSCORE_SAFE_FIELDS = _BIB_URL_FIELDS



#: Combining marks and invisible format characters pdflatex refuses
#: ("! LaTeX Error: Unicode character U+0307 not set up for use with LaTeX").
#: NFC first composes ordinary accents (e + U+0301 -> é); whatever remains is
#: a mark with no precomposed Latin form and is removed.
_COMBINING_MARK_RE = re.compile(
    "[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20f0"
    "\u200b-\u200f\ufeff]"
)


def normalise_unicode_for_latex(text: str) -> tuple[str, int]:
    """Normalise combining marks/invisible characters so pdflatex can set them.

    Phase 1i round 2/3: the bibliography carried a decomposed Turkish dotted i
    ("Demi\u0307rta\u015f" for Demirta\u015f), which biblatex copied into the .bbl
    as family={Demi\u0307rta\u015f}; pdflatex then failed with "Unicode character
    \u0307 (U+0307) not set up for use with LaTeX" three times (psy_hsls and
    ho_psy_efficacy r3). NFC leaves i + U+0307 decomposed (no precomposed form),
    so the remaining mark is dropped, recovering the intended spelling.
    Returns (text, number of characters changed).
    """
    import unicodedata

    value = unicodedata.normalize("NFC", str(text or ""))
    value, removed = _COMBINING_MARK_RE.subn("", value)
    value = value.replace("\u00a0", " ")
    return value, int(removed)



#: An author field in a BibTeX entry (no nested braces in an author list).
_AUTHOR_FIELD_RE = re.compile(r"(?is)(\bauthor\s*=\s*\{)([^{}]*?)(\})")


def repair_author_field_commas(bib_text: str) -> tuple[str, int]:
    """Collapse the ",, " produced by a suffix pop in an author field.

    Phase 1i round 3: "Engelhard, George,, Jr." and "Cordel, Macario O.,, II"
    made biber reject the entries ("Name ... has too many commas, skipping
    entry"), so every \textcite to them was undefined (psy_hsls, ho_pred).
    The upstream normalize_person_name fix stops producing the double comma;
    this is the bibliography-side safety net so a source bug cannot survive.
    Every author name goes through the ONE shared canonical helper
    (src.bibliography.canonical_bibtex_author_name): "von Last, Jr, First".
    The same helper feeds the finalize safety net, so both nets produce the
    same bytes for the same input.
    """
    from src.bibliography import canonical_bibtex_author_name

    fixed = 0

    def _repair(match: re.Match[str]) -> str:
        nonlocal fixed
        value = match.group(2)
        names = re.split(r"\s+and\s+", value)
        repaired = " and ".join(
            canonical_bibtex_author_name(name) for name in names
        )
        if repaired != value:
            fixed += 1
        return match.group(1) + repaired + match.group(3)

    return _AUTHOR_FIELD_RE.sub(_repair, str(bib_text or "")), int(fixed)


def sanitize_bib(bib_text: str) -> tuple[str, int]:
    r"""Escape & % _ inside BibTeX field values, never inside URL/DOI fields.

    A "&" in a title is invisible to the manuscript's own escaping pass and
    kills the compile at \printbibliography, where pdflatex reports the line
    after it. The bibliography is part of the document, so it gets the same
    treatment as the text -- EXCEPT for doi/eprint/url fields and the whole
    thebibliography environment, which are protected spans (Phase 1d §2.2).
    """
    bib_text, fixed = normalise_unicode_for_latex(bib_text)
    bib_text, author_commas = repair_author_field_commas(bib_text)
    fixed += author_commas
    out: list[str] = []
    i = 0
    n = len(bib_text)
    in_value = 0
    field = ""
    while i < n:
        ch = bib_text[i]
        if ch == "\\":
            out.append(bib_text[i:i + 2])
            i += 2
            continue
        if in_value:
            if ch == "{":
                in_value += 1
            elif ch == "}":
                in_value -= 1
            elif ch in "&%_" and not (field in _BIB_UNDERSCORE_SAFE_FIELDS):
                out.append("\\" + ch)
                fixed += 1
                i += 1
                continue
            out.append(ch)
            i += 1
            continue
        field_match = re.match(r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*", bib_text[i:])
        if field_match:
            field = field_match.group(1).lower()
            out.append(field_match.group(0))
            i += field_match.end()
            if i < n and bib_text[i] == "{":
                out.append("{")
                in_value = 1
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), fixed


def parse_log_errors(log_text: str, limit: int = 40) -> list[dict[str, Any]]:
    """Every "!" error in a pdflatex log, with the line that produced it."""
    errors: list[dict[str, Any]] = []
    lines = log_text.splitlines()
    for index, line in enumerate(lines):
        match = _PDFLATEX_ERROR.match(line.strip())
        if not match:
            continue
        message = match.group("message").strip()
        source_line = None
        context = ""
        for probe in lines[index: index + 12]:
            found = re.match(r"l\.(\d+)\s*(.*)", probe.strip())
            if found:
                source_line = int(found.group(1))
                context = found.group(2)[:200]
                break
        errors.append({"message": message, "line": source_line, "context": context})
        if len(errors) >= limit:
            break
    return errors


_UNRESOLVED_RE = re.compile(
    r"(?P<kind>Reference|Citation)\s+[\x60'\"](?P<key>[^\x60'\"]+)[\x60'\"]\s+"
    r"on\s+page\s+\d+\s+undefined",
    re.IGNORECASE,
)


def parse_log_unresolved(log_text: str) -> dict[str, list[str]]:
    """Undefined references and citations are ERRORS for this phase.

    pdflatex classifies them as warnings, which is why "Table ??" survived a
    build that counted zero errors. A reader cannot follow a reference that
    resolves to question marks, so the release decision treats it as a
    compile failure.
    """
    refs: list[str] = []
    cites: list[str] = []
    for match in _UNRESOLVED_RE.finditer(log_text or ""):
        key = match.group("key").strip()
        if match.group("kind").lower() == "reference":
            refs.append(key)
        else:
            cites.append(key)
    return {
        "references": sorted(set(refs)),
        "citations": sorted(set(cites)),
    }


def _numbers_key_prefixes(output_dir: str) -> list[str]:
    """Registered key roots from this run's numbers.tex, for the PDF scan."""
    path = os.path.join(output_dir, "numbers.tex")
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return []
    return re.findall(r"num@([A-Za-z0-9_.\-]+)\\endcsname", text)


def _escape_line(line: str, char: str) -> str:
    r"""Escape one character on one line, outside existing escapes.

    Phase 1c: never inside \val, \ref, \label, \cite or \input. The
    Phase 1b version escaped every underscore on the failing line, including
    the ones inside a \val key -- which is how a correct key became an
    "unknown number key" and then got printed as text.
    """
    return _escape_outside_spans(line, char)


#: Which character each pdflatex message blames.
_MESSAGE_CHAR = (
    (r"Missing \$ inserted", "_"),
    (r"Misplaced alignment tab", "&"),
    (r"macro parameter character", "#"),
)


def apply_deterministic_fixes(
    tex: str, errors: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    """Fix the reported lines for the errors that have a known cause.

    Only the line pdflatex named is touched, and only by escaping the character
    its message named. Anything else is left for the model pass, because a
    repair that rewrites unchecked text is a second, silent author.
    """
    lines = tex.splitlines()
    applied: list[dict[str, Any]] = []
    before_spans = protected_span_texts(tex)
    for error in errors:
        line_no = error.get("line")
        if not isinstance(line_no, int) or not (1 <= line_no <= len(lines)):
            continue
        for pattern, char in _MESSAGE_CHAR:
            if re.search(pattern, error.get("message", "")):
                before = lines[line_no - 1]
                after = _escape_line(before, char)
                if after != before:
                    candidate = list(lines)
                    candidate[line_no - 1] = after
                    # A deterministic fix may not touch a protected span.
                    # The per-line escaper already skips them; this is the
                    # second, document-level assertion that makes the rule
                    # executable rather than aspirational.
                    if protected_span_texts("\n".join(candidate)) != before_spans:
                        break
                    lines = candidate
                    applied.append(
                        {
                            "line": line_no,
                            "char": char,
                            "message": error.get("message"),
                            "before": before[:160],
                            "after": after[:160],
                        }
                    )
                break
    return "\n".join(lines), applied


@dataclass
class RepairResult:
    errors_before: int = 0
    errors_after: int = 0
    rounds: int = 0
    escapes: int = 0
    deterministic_fixes: int = 0
    model_repairs: int = 0
    remaining: list[dict[str, Any]] = field(default_factory=list)
    unresolved_references: list[str] = field(default_factory=list)
    unresolved_citations: list[str] = field(default_factory=list)
    pdf_integrity: dict[str, Any] = field(default_factory=dict)
    model_repair_rejected: int = 0
    deleted_refs: list[dict[str, Any]] = field(default_factory=list)
    #: Phase 1j batch 35: sentences the jargon pass removed whole (the
    #: Writer's echo of its own instruction), with their text.
    deleted_echoes: list[dict[str, Any]] = field(default_factory=list)
    #: Round nine (N10 Part 4): bibliography field edits made before the compile.
    bib_field_edits: list[dict[str, Any]] = field(default_factory=list)
    #: Phase 1j batch 41: refs, at the Writer stage, to displays the assembler
    #: will place (their labels do not exist yet); kept, not deleted.
    pending_display_refs: list[str] = field(default_factory=list)

    @property
    def reference_errors(self) -> int:
        return len(self.unresolved_references) + len(self.unresolved_citations)

    @property
    def latex_clean(self) -> bool:
        return self.errors_after == 0

    @property
    def clean(self) -> bool:
        """No LaTeX errors and no unresolved reference or citation."""
        return self.errors_after == 0 and self.reference_errors == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "errors_before": self.errors_before,
            "errors_after": self.errors_after,
            "rounds": self.rounds,
            "escapes": self.escapes,
            "deterministic_fixes": self.deterministic_fixes,
            "model_repairs": self.model_repairs,
            "model_repair_rejected": self.model_repair_rejected,
            "deleted_refs": self.deleted_refs,
            "deleted_echoes": self.deleted_echoes,
            "bib_field_edits": self.bib_field_edits,
            "clean": self.clean,
            "latex_clean": self.latex_clean,
            "reference_errors": self.reference_errors,
            "unresolved_references": self.unresolved_references,
            "unresolved_citations": self.unresolved_citations,
            "pdf_integrity": self.pdf_integrity,
            "remaining": self.remaining[:10],
        }


#: What the run keeps of the Writer-stage compile's errors (writer_stage_record).
WRITER_STAGE_ERRORS_KEPT = 5
WRITER_STAGE_MESSAGE_CHARS = 200
WRITER_STAGE_CONTEXT_CHARS = 120


def writer_stage_record(repair: "RepairResult") -> dict[str, Any]:
    """What the run keeps of the compile that follows the Writer stage.

    finalize compiles again and its record replaces ctx.latex_repair, so the
    errors of the Writer-stage compile were kept nowhere: the run's errors said
    "LaTeX errors after repair: 1 (1 before)" and no record said what the error
    was (round 103, x1mtheff_itr; the text was a Unicode star in a retrieved
    title, found only in a saved prompt). This record is kept beside
    latex_repair and is never replaced. It is a record only: the release
    decision reads latex_repair, as before.
    """
    kept = []
    for error in (repair.remaining or [])[:WRITER_STAGE_ERRORS_KEPT]:
        if not isinstance(error, dict):
            continue
        kept.append({
            "line": error.get("line"),
            "message": str(error.get("message") or "")[:WRITER_STAGE_MESSAGE_CHARS],
            "context": str(error.get("context") or "")[:WRITER_STAGE_CONTEXT_CHARS],
        })
    return {
        "errors_before": repair.errors_before,
        "errors_after": repair.errors_after,
        "rounds": repair.rounds,
        "model_repairs": repair.model_repairs,
        "model_repair_rejected": repair.model_repair_rejected,
        "remaining_total": len(repair.remaining or []),
        "remaining": kept,
    }



# ---------------------------------------------------------------------------
# Phase 1h section 3 (J3): the software-name scrub may only touch reader prose
# ---------------------------------------------------------------------------
#: Package / identifier substitutions for reader prose (Phase 1e H7, moved from
#: finalize in Phase 1h). These state the same method in words; they are the
#: repair behind the code_identifier_in_prose fact, not a page-style filter.
#:
#: Phase 1h fixes the cause of the ITR cell's eight LaTeX errors: these
#: replacements used to run over EVERY byte of paper.tex, including \val{}
#: keys, citation keys, file names and the Software paragraph. The ITR keys
#: results.sensitivity.dowhy_refuters.random_common_cause.new_effect became
#: "random-common-cause refutation" inside \val{...}, so pdflatex reported
#: eight "Unknown number key" errors; the released 1f ITR paper printed
#: "the sensitivity analysis 0.13" in its Software paragraph and lost its
#: refuter numbers behind an unescaped "%". sanitise_software_talk() below
#: applies the same table only outside scrub_protected_spans().
_SOFTWARE_TALK_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    # Ordered, longest first. The Phase 1e table rewrote "the econml library"
    # to "the the heterogeneous-effect estimator library" and "\emph{the DoWhy}"
    # to "\emph{the sensitivity analysis}" (H7): a package name sits inside a
    # noun phrase, so the replacement has to own the whole phrase, not the name.
    (
        r"\bthe\s+DoWhy\s+refuters\b",
        "the sensitivity refutation analyses",
    ),
    (r"\bDoWhy\s+refuters\b", "sensitivity refutation analyses"),
    (
        r"\bthe\s+DoWhy\b(?:\s+(?:library|package|module))?\s+"
        r"(was|is|were|are)\s+unavailable\b",
        r"the sensitivity analysis \1 unavailable",
    ),
    (
        r"\bthe\s+econml\b(?:\s+(?:library|package|module))?\s+"
        r"(was|is|were|are)\s+unavailable\b",
        r"the heterogeneous-effect estimator \1 unavailable",
    ),
    (r"\bthe\s+DoWhy\s+module\b", "the sensitivity analysis"),
    (r"\bDoWhy\s+module\b", "the sensitivity analysis"),
    (r"\bthe\s+econml\s+package\b", "the heterogeneous-effect estimator"),
    (r"\beconml\s+package\b", "the heterogeneous-effect estimator"),
    (r"\bthe\s+econml\s+module\b", "the heterogeneous-effect estimator"),
    (r"\beconml\s+module\b", "the heterogeneous-effect estimator"),
    (r"\bdowhy\s+module\b", "the sensitivity analysis"),
    (r"\b(?:DoWhy|dowhy)\b", "the sensitivity analysis"),
    (r"\beconml\b", "the heterogeneous-effect estimator"),
    # Library/package/module names left after the phrases above: drop the noun
    # rather than leave "the X library was unavailable" as a dangling noun.
    (
        r"\b(?:library|package|module)\s+(?:was|is|were|are)\s+unavailable\b",
        "could not be run in this environment",
    ),
    (r"\bmodule\s+was\s+unavailable\b", "could not be run in this environment"),
    (r"\bplacebo_treatment_refuter\b", "placebo-treatment refutation"),
    (r"\brandom_common_cause\b", "random-common-cause refutation"),
    (r"\bdata_subset_refuter\b", "data-subset refutation"),
    (r"\badd_unobserved_common_cause\b", "unobserved-confounding refutation"),
    # Phase 1g 7.2 I36: the unanchored error/exception and Traceback rules
    # were removed; the runtime message is removed only inside a tool-error
    # span by src/prose_sanitizer.py (the two I36 prose sentences are left
    # byte-identical).
)

#: Deterministic repairs for the substitution's own grammar. H7: the Phase 1e
#: sanitizer produced "The the heterogeneous-effect estimator library was
#: unavailable" and "\emph{the sensitivity analysis} library" -- a doubled
#: article and a determiner inside \emph. These run after the table.
_SOFTWARE_TALK_GRAMMAR: tuple[tuple[str, str], ...] = (
    # "the the X" / "The the X" -> one article (keeps the capitalisation).
    (r"\b([Tt]he)\s+the\s+", r"\1 "),
    # Phase 1j batch 38: the three entries below act on the table's own
    # phrases only. Counted (and so written) since this batch, as written they
    # also turned "\emph{a priori}" into "\emph{priori}" and "the A and B
    # forms" into "the and B forms" (the batch's review).
    (
        r"\bthe\s+(?:The|A|An)\s+(?=(?:sensitivity analysis|heterogeneous-effect estimator)\b)",
        r"the ",
    ),
    # "\emph{the X}" -> "\emph{X}": a determiner inside an emphasis group is
    # what the owner called out; the phrase reads with the surrounding article.
    (
        r"\\emph\{the\s+(sensitivity analysis|heterogeneous-effect estimator)\}",
        r"\\emph{\1}",
    ),
    # "\emph{the X} library" leaks a determiner too.
    (
        r"\\emph\{(?:a|an)\s+(sensitivity analysis|heterogeneous-effect estimator)\}",
        r"\\emph{\1}",
    ),
    # "the X library was unavailable" left over from an article the table kept.
    # Phase 1j batch 38: only the table's own phrases. For any words X this
    # entry deleted a noun the Writer meant ("the mathematics-course module of
    # the base-year questionnaire", "the lavaan package", "the item response
    # package"; 11 phrases in the recorded runs, 2 of them in written papers).
    (
        r"\bthe\s+(sensitivity analysis|heterogeneous-effect estimator)\s+"
        r"(?:library|package|module)\b",
        r"the \1",
    ),
)

#: Phase 1j batch 38: "DoWhy" used as a modifier of a refutation-family noun
#: ("two DoWhy refutation tests", "The DoWhy placebo-treatment refuter") is
#: dropped, not replaced. The bare-name entry of the table above wrote "two the
#: sensitivity analysis refutation tests" into round 107's released paper (a
#: reader by the owner's standard caught it) and "The planned the sensitivity
#: analysis refutation checks" into round 2's. "DoWhy refuters" keeps the
#: table's own phrase entries.
#: After a determiner or a number ("the", "two", "planned" ...) the name stands
#: before a noun: every noun of the refutation family may follow it.
_MODIFIER_AFTER_DETERMINER_RE = re.compile(
    r"(\b(?:the|a|an|two|three|four|both|each|all|planned|these|those|its|our|their|any|no)\s+)"
    r"(?:DoWhy|dowhy)\s+(?=(?:refutation|refutations|refuter|placebo|random|robustness|"
    r"sensitivity|check|checks|test|tests|battery|batteries)\b)",
    re.IGNORECASE,
)
#: Without one (a sentence start), only nouns that cannot be verbs: "DoWhy tests
#: whether ..." keeps a subject (the bare-name entry below), "DoWhy refutation
#: tests were run" loses the name (the batch's second look).
_MODIFIER_NAME_RE = re.compile(
    r"\b(?:DoWhy|dowhy)\s+(?=(?:refutation|refutations|refuter|placebo|robustness|"
    r"battery|batteries)\b)",
    re.IGNORECASE,
)
#: Tokens after which a period is not a sentence end (the list of
#: src.bibliography._SENTENCE_ABBREVIATIONS, with "al" and "etc").
_CAPITAL_ABBREVIATIONS = frozenset(
    {
        "e.g", "i.e", "al", "etc", "vs", "cf", "fig", "figs", "no", "nos", "dr",
        "prof", "approx", "ca", "eq", "eqs", "sec", "ref", "refs", "vol",
        "vols", "pp", "p",
    }
)
_SECTION_HEAD_END_RE = re.compile(r"\\(?:(?:sub)*section|paragraph)\*?\{[^{}]*\}$")
_PARAGRAPH_BREAK_END_RE = re.compile(r"\n[ \t]*\n[ \t]*$")


def _drop_modifier_package_names(tex: str) -> tuple[str, int]:
    """Drop a package name that modifies a refutation-family noun (batch 38).

    Outside the protected spans only (\\val{}, citations, the Software
    paragraph ...). A name that began a sentence leaves the next word with a
    capital.
    """
    spans = scrub_protected_spans(tex)
    pieces: list[str] = []
    last = 0
    count = 0
    for match in _MODIFIER_AFTER_DETERMINER_RE.finditer(tex):
        if _in_any_span(spans, match.start(), match.end()):
            continue
        pieces.append(tex[last:match.start()] + match.group(1))
        last = match.end()
        count += 1
    if count:
        pieces.append(tex[last:])
        tex = "".join(pieces)
        spans = scrub_protected_spans(tex)
        pieces, last = [], 0
    determiner_count = count
    count = 0
    for match in _MODIFIER_NAME_RE.finditer(tex):
        if _in_any_span(spans, match.start(), match.end()):
            continue
        prefix = tex[:match.start()]
        head = prefix.rstrip()
        starts_sentence = (
            not head
            or head[-1] in ".!?"
            or bool(_PARAGRAPH_BREAK_END_RE.search(prefix))
            or bool(_SECTION_HEAD_END_RE.search(head))
        )
        pieces.append(tex[last:match.start()])
        last = match.end()
        if starts_sentence and last < len(tex):
            pieces.append(tex[last].upper())
            last += 1
        count += 1
    if not count:
        return tex, determiner_count
    pieces.append(tex[last:])
    return "".join(pieces), count + determiner_count

#: A file name in prose (results.json, numbers.tex, fig1.png ...). A rewrite
#: may not touch one: the name is a pointer to an artifact, not a word.
_FILE_NAME_SCRUB_RE = re.compile(
    r"\b[A-Za-z0-9_][A-Za-z0-9_.\-/\\]*\."
    r"(?:csv|json|yaml|yml|tex|log|pdf|png|jpe?g|tiff?|svg|py|rds|dta|bib|bbl)\b",
    re.IGNORECASE,
)

_SOFTWARE_VERSION_TOKEN_RE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9_.+-]*\s+\d+(?:\.\d+)+\b"
)
_SOFTWARE_ENVIRONMENT_RE = re.compile(
    r"(?i)\b(?:python|r)\s+\d+(?:\.\d+)+|\bsoftware\b"
)


def software_paragraph_spans(tex: str) -> list[tuple[int, int]]:
    """Paragraph spans that list the run environment's packages and versions.

    The owner's exception: a Software paragraph names its packages and their
    versions. The scrub must not rewrite "dowhy 0.13" there into "the
    sensitivity analysis 0.13" (the released 1f ITR paper did exactly that).
    """
    spans: list[tuple[int, int]] = []
    parts = re.split(r"(\n\s*\n)", str(tex or ""))
    offset = 0
    for index in range(0, len(parts), 2):
        body = parts[index]
        start = offset
        end = offset + len(body)
        versions = _SOFTWARE_VERSION_TOKEN_RE.findall(body)
        if (
            len(versions) >= 3
            and _SOFTWARE_ENVIRONMENT_RE.search(body)
            and re.search(r"\b(?:package|library|version)s?\b", body, re.IGNORECASE)
            or (
                len(versions) >= 3
                and re.search(r"(?i)\b(?:python|r)\s+\d+(?:\.\d+)+", body)
            )
        ):
            spans.append((start, end))
        offset = end + (len(parts[index + 1]) if index + 1 < len(parts) else 0)
    return spans


def scrub_protected_spans(tex: str) -> list[tuple[int, int]]:
    r"""Every span the Phase 1h scrub must not change.

    Protected LaTeX commands and arguments (\val, \ref, \label, \cite,
    \input, \url, the bibliography ...), file names, and the Software
    paragraph. This is the rule J3 asks for: a repair states software in words
    in the prose, never inside a key, a label, a citation or a file name.
    """
    spans = [(start, end) for start, end, _text in protected_spans(tex)]
    spans.extend(software_paragraph_spans(tex))
    for match in _FILE_NAME_SCRUB_RE.finditer(tex):
        spans.append((match.start(), match.end()))
    spans.sort()
    return spans


def _in_any_span(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    return any(span_start <= start and end <= span_end for span_start, span_end in spans)


def _apply_replacements_outside_spans(
    tex: str,
    table: tuple[tuple[str, str], ...],
    *,
    flags: int = 0,
) -> tuple[str, int]:
    """Apply one (pattern, replacement) table only outside scrub_protected_spans."""
    total = 0
    for pattern, replacement in table:
        spans = scrub_protected_spans(tex)
        regex = re.compile(pattern, flags)
        pieces: list[str] = []
        last = 0
        count = 0
        for match in regex.finditer(tex):
            if _in_any_span(spans, match.start(), match.end()):
                continue
            pieces.append(tex[last:match.start()])
            expanded = match.expand(replacement)
            if expanded and expanded[0].islower():
                prefix = tex[:match.start()]
                head = prefix.rstrip()
                starts_sentence = (
                    not head
                    or head[-1] in ".!?"
                    or bool(_PARAGRAPH_BREAK_END_RE.search(prefix))
                    or bool(_SECTION_HEAD_END_RE.search(head))
                )
                if starts_sentence:
                    expanded = expanded[0].upper() + expanded[1:]
            pieces.append(expanded)
            last = match.end()
            count += 1
        if count:
            pieces.append(tex[last:])
            tex = "".join(pieces)
            total += count
    return tex, total


#: Plain number-formatting macros the Writer sometimes emits although they are
#: outside the restricted LaTeX subset (Phase 1e section 2.5). They are pure
#: formatting, so dropping the wrapper keeps the numeral byte-for-byte.
#: Phase 1i round 1: ho_psy_efficacy's Writer emitted \num{3}; the subset repair
#: left it and the release compile failed with 'Undefined control sequence'.
_PLAIN_NUMBER_COMMANDS = ('num', 'qty', 'numlist', 'ang', 'percent')
_PLAIN_NUMBER_RE = re.compile(
    r"\\(?:" + "|".join(_PLAIN_NUMBER_COMMANDS) + r")\*?\s*(?:\[[^\]]*\]\s*)?\{"
)


def neutralise_plain_number_commands(
    tex: str, log_fn: Optional[Callable[[str], None]] = None
) -> tuple[str, int]:
    """Strip number-formatting wrappers, keeping their numeral content.

    The fixed analysis writes numbers through \val{...} keys or as plain
    numerals. A siunitx-style wrapper (\num{3}) is not in the Writer's
    restricted subset and is not defined by the template, so it can never
    compile; removing the wrapper is deterministic and loses no numeral.
    Returns (text, number of wrappers neutralised).
    """
    value = str(tex or '')
    pieces: list[str] = []
    cursor = 0
    count = 0
    for match in _PLAIN_NUMBER_RE.finditer(value):
        depth = 1
        index = match.end()
        while index < len(value) and depth:
            if value[index] == '{':
                depth += 1
            elif value[index] == '}':
                depth -= 1
            index += 1
        if depth:
            continue
        pieces.append(value[cursor:match.start()])
        pieces.append(value[match.end():index - 1])
        cursor = index
        count += 1
    if count:
        pieces.append(value[cursor:])
        value = ''.join(pieces)
    if count and log_fn is not None:
        log_fn(
            'Finalize (c0): neutralised '
            + str(count)
            + ' number-formatting command(s) outside the Writer subset'
        )
    return value, count


#: The fix trial (2026-11-17): a sample size where a version belongs.  In four
#: of the 61 recorded 1j papers, all psychometric, the Writer wrote "All
#: estimation was carried out in R \val{data_report.analytic_n} through ..."
#: or "... in R \val{data_report.n_train} times over ...": a count key right
#: after the runtime's name, printed as "R 19,086" and "R 11,663 times".  No
#: key holds a version; the versions are in the Writer's prompt as text, and
#: each of the four papers states them in the same sentence or within the
#: next two.  software_version_mismatch does not see the sentence: it reads
#: the prose with every \val{...} taken out.  The model's own consistency
#: review saw it in two of the four runs and its rewrite failed both times.
#: A preposition, the runtime's name, then one \val{...}, then perhaps "times".
#: The preposition is a word of its own, not a command's name ("\in R").
_RUNTIME_COUNT_KEY_RE = re.compile(
    r"(?P<lead>(?<![\\\w])(?:in|under|using|with)[ \t]+(?:R|Python))"
    r"(?P<removed>[ \t]+\\val\{(?P<key>[^{}\s]+)\}(?P<times>[ \t]+times\b)?)"
)
#: What must follow the key (and its "times") for the key to be taken out:
#: one of the three words that follow it in the recorded papers ("through",
#: "times over", "using").  Before anything else the sentence stays as the
#: Writer wrote it: a noun the count could count, a word that carries a
#: number on ("to", "and", "or more", "in total", "by", "at a time"), a
#: punctuation mark (a list of numbers can follow a comma), a per cent sign,
#: a second key, the end of a line.  And one of the three words does not
#: count when a key or a digit comes right after it ("through \val{...}",
#: "over 3"): then it carries a number on too.
_AFTER_RUNTIME_KEY_RE = re.compile(
    r"[ \t]+(?:through|over|using)\b(?![ \t]*(?:\\val\b|\d))"
)
#: The last part of a key that is a sample size.  Only such a key takes a
#: following "times" with it: "in R \val{data_report.n_train} times" says the
#: estimation ran a sample-size's number of times, which no run did.
_SAMPLE_SIZE_KEY_LEAVES = frozenset({
    "n", "n_train", "n_test", "analytic_n", "original_n", "n_analytic",
    "n_total", "n_obs", "n_used", "n_complete", "n_students",
    "n_respondents", "sample_size",
})
#: A word anywhere in a key's path that makes its count a number of
#: repetitions: "run in R \val{...bootstrap.n} times" can be a true sentence.
_REPETITION_KEY_WORDS = frozenset({
    "boot", "bootstrap", "bootstraps", "resample", "resamples", "resampling",
    "iter", "iters", "iteration", "iterations", "rep", "reps", "repeat",
    "repeats", "replication", "replications", "replicate", "replicates",
    "draw", "draws", "fold", "folds", "split", "splits", "cv", "seed",
    "seeds", "refit", "refits", "bag", "bags", "run", "runs", "imputation",
    "imputations", "permutation", "permutations", "perm", "sim", "sims",
    "simulation", "simulations", "tree", "trees", "estimators", "epochs",
    "trials", "starts", "restarts",
})
_NUMBERS_KIND_LINE_RE = re.compile(r"^% .+?  \[(?P<kind>[a-z_]+)\](?:  \(.*)?$")
_NUMBERS_MACRO_LINE_RE = re.compile(
    r"^\\expandafter\\newcommand\\csname num@(?P<key>.+?)\\endcsname\{"
)


def count_keys_of_numbers_tex(numbers_tex: str) -> set[str]:
    r"""The keys the run's own numbers.tex calls a count.

    src.numbers.render_macros writes two lines a key: a comment with the
    key's source path and its kind ("% <source>  [count]  (<label>)"), then
    the definition "\expandafter\newcommand\csname num@<key>\endcsname{...}".
    The key a paper cites is the one of the definition; the comment's source
    path can differ from it (a value label with a space in it).  So the kind
    is read from the comment and the key from the definition under it.
    """
    keys: set[str] = set()
    pending: Optional[str] = None
    for line in str(numbers_tex or "").splitlines():
        kind = _NUMBERS_KIND_LINE_RE.match(line)
        if kind:
            pending = kind.group("kind")
            continue
        macro = _NUMBERS_MACRO_LINE_RE.match(line)
        if macro and pending == "count":
            keys.add(macro.group("key"))
        pending = None
    return keys


def _is_sample_size_key(key: str) -> bool:
    """True for a key whose last part names a sample size and whose path names no repetition."""
    parts = [part for part in str(key).lower().split(".") if part]
    if not parts or parts[-1] not in _SAMPLE_SIZE_KEY_LEAVES:
        return False
    words = {word for part in parts for word in re.split(r"[_\W]+", part) if word}
    return not (words & _REPETITION_KEY_WORDS)


def drop_count_key_after_runtime_name(
    tex: str, count_keys: set[str]
) -> tuple[str, list[dict[str, Any]]]:
    r"""Take out a count key that stands where a runtime's version belongs.

    "carried out in R \val{data_report.analytic_n} through" becomes "carried
    out in R through"; "in R \val{data_report.n_train} times over" becomes "in
    R over".  The rule:
    - the name is R or Python and follows in, under, using or with, in lower
      case and as a word of its own;
    - the key is one the run's numbers.tex calls a count (*count_keys*);
    - what follows the key is "through", "over" or "using", the three words
      that follow it in the recorded papers, and no key or digit comes right
      after that word; before anything else, such as a noun the count could
      count or a punctuation mark, the sentence is left alone;
    - a following "times" goes with the key only when the key's last part
      is a sample size (n, n_train, analytic_n, ...) and no part of its path
      names a repetition; otherwise the sentence is left alone;
    - a comment line, and the text after a % on a line, are not read.
    Nothing else of the sentence changes.  Returns (text, one record a
    removal: the name, the key, what was removed and the line).
    """
    value = str(tex or "")
    if not count_keys or "\\val{" not in value:
        return value, []
    records: list[dict[str, Any]] = []
    lines = value.split("\n")
    for index, line in enumerate(lines):
        comment = re.search(r"(?<!\\)%", line)
        code = line if comment is None else line[: comment.start()]
        rest = "" if comment is None else line[comment.start():]
        if "\\val{" not in code:
            continue

        def _replace(match: re.Match[str]) -> str:
            key = match.group("key")
            if key not in count_keys:
                return match.group(0)
            if match.group("times") and not _is_sample_size_key(key):
                return match.group(0)
            if not _AFTER_RUNTIME_KEY_RE.match(match.string[match.end():]):
                return match.group(0)
            records.append(
                {
                    "name": match.group("lead").split()[-1],
                    "key": key,
                    "removed": match.group("removed").strip(),
                    "line": index + 1,
                }
            )
            return match.group("lead")

        new_code = _RUNTIME_COUNT_KEY_RE.sub(_replace, code)
        if new_code != code:
            lines[index] = new_code + rest
    if not records:
        return value, []
    return "\n".join(lines), records


def sanitise_software_talk(
    tex: str, log_fn: Optional[Callable[[str], None]] = None
) -> tuple[str, int]:
    """Remove package names / refuter identifiers from reader prose only.

    Phase 1h section 3 (J3): same substitutions as the Phase 1e/1g scrub, but
    they never run inside a protected span, a file name, or the Software
    paragraph, and the "refututation" typo in the fan-out phrase is gone.
    Returns (text, number of substitutions) like the old finalize helper, so
    the integrator's hook is a body delegation, not a call-site change.
    """
    # Phase 1i round 1: strip number-formatting macros that are outside the
    # Writer subset and undefined in the template BEFORE any compile.
    tex, _number_commands = neutralise_plain_number_commands(tex, log_fn)
    replaced = int(_number_commands)
    tex, _modifier_count = _drop_modifier_package_names(tex)
    tex, _replacement_count = _apply_replacements_outside_spans(
        tex, _SOFTWARE_TALK_REPLACEMENTS, flags=re.IGNORECASE
    )
    tex, _grammar_count = _apply_replacements_outside_spans(
        tex, _SOFTWARE_TALK_GRAMMAR
    )
    # Phase 1j batch 38: count the name substitutions too. The count left them
    # out, so content_repairs.software_names_replaced read 0 when names were
    # swapped, and finalize, which writes the step only when a count is above
    # zero, dropped the scrub's edits on 8 recorded runs.
    replaced += int(_modifier_count) + int(_replacement_count) + int(_grammar_count)
    # Phase 1g 7.2 I36: anchored runtime-error removal, only inside a
    # tool-error span; ordinary prose is never rewritten.
    from src.prose_sanitizer import sanitise_runtime_error_spans

    tex, runtime_replaced = sanitise_runtime_error_spans(tex)
    replaced += runtime_replaced
    # A replacement that starts a sentence must start it with a capital, or the
    # substituted method phrase reads as a typo. Only the article is touched.
    # Phase 1j batch 38: counted too, so that a sentence start it repairs is
    # written (finalize writes the step only when a count is above zero); and
    # since it is now written, a period after an abbreviation is not a sentence
    # end ("vs. the", "e.g. the"). A period after a number is one: "Table 2.
    # DoWhy was then used" reads "Table 2. The sensitivity analysis ...".
    capitalised = 0

    def _capitalise(match: re.Match[str]) -> str:
        nonlocal capitalised
        if match.group(1).startswith("."):
            before = match.string[: match.start(1)].rstrip()
            token = re.split(r"\s+", before)[-1].lower().strip(",;:()") if before else ""
            if token in _CAPITAL_ABBREVIATIONS:
                return match.group(0)
        capitalised += 1
        return match.group(1) + "The"

    tex = re.sub(r"(^|[.!?]\s+)(the)\b", _capitalise, tex)
    replaced += capitalised
    if replaced and log_fn is not None:
        log_fn(
            "Finalize (c0): replaced "
            + str(replaced)
            + " software/package name(s) in prose with their method description"
        )
    return tex, replaced



_ABSTRACT_ENV_RE = re.compile(r"\\\\(begin|end)\\{abstract\\}")


def incomplete_document_problems(tex: str) -> list[str]:
    """Reasons the document is structurally incomplete (Phase 1i round 2).

    A response cut off at the token ceiling, or a model that wraps its abstract
    in an ``abstract`` environment inside the template's ``\\abstract{...}``
    macro, produces a document LaTeX cannot finish. The round-2 paired cell
    reported ``! LaTeX Error: \\begin{abstract} on input line 183 ended by
    \\end{document}`` and the release path only saw a generic LaTeX error. This
    producer names the class so the Writer can retry and the release path can
    treat it as a deterministic retry signal rather than a compile failure.
    """
    problems: list[str] = []
    value = str(tex or "")
    if not value.strip():
        return ["the document is empty"]
    if "\\begin{document}" not in value:
        problems.append("no \\begin{document}")
    if not re.search(r"\\end\{document\}\s*$", value):
        problems.append("no closing \\end{document} (the response was probably cut off)")
    begins = len(re.findall(r"\\begin\{abstract\}", value))
    ends = len(re.findall(r"\\end\{abstract\}", value))
    if begins or ends:
        if begins > ends:
            problems.append(
                "\\begin{abstract} is opened "
                + str(begins)
                + " time(s) and never closed"
            )
        elif ends > begins:
            problems.append("\\end{abstract} appears without \\begin{abstract}")
        elif _abstract_wrapper_span(value) is not None and begins:
            problems.append(
                "the template's \\abstract{...} macro contains an abstract "
                "environment (double-wrapped abstract)"
            )
    return problems


def _abstract_wrapper_span(tex: str) -> tuple[int, int] | None:
    """Byte span of the template's ``\\abstract{...}`` argument, if present."""
    match = re.search(r"\\abstract\s*\{", tex)
    if match is None:
        return None
    depth = 1
    index = match.end()
    while index < len(tex) and depth:
        if tex[index] == "{":
            depth += 1
        elif tex[index] == "}":
            depth -= 1
        index += 1
    if depth:
        return (match.start(), len(tex))
    return (match.start(), index)


def repair_incomplete_document(tex: str) -> tuple[str, dict]:
    """Deterministically repair the template-collision class (Phase 1i round 2).

    Only the safe, loss-free case is repaired: an abstract environment the model
    nested inside the template's ``\\abstract{...}`` macro is stripped, because
    the macro already supplies the group (the round-2 paired cell's LaTeX error).
    A missing ``\\end{document}`` is NOT manufactured here: that is a truncated
    response, and the Writer retry / release retry signal owns it. Returns
    ``(text, record)`` with problems before and after.
    """
    value = str(tex or "")
    problems_before = incomplete_document_problems(value)
    record: dict = {
        "ran": True,
        "problems_before": list(problems_before),
        "fixes": [],
        "problems_after": [],
    }
    if not problems_before:
        return value, record
    span = _abstract_wrapper_span(value)
    if span is not None and "abstract" in value[span[0]: span[1]]:
        left, right = span
        body = value[left:right]
        if re.search(r"\\begin\{abstract\}|\\end\{abstract\}", body):
            cleaned = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}", "", body)
            cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
            value = value[:left] + cleaned + value[right:]
            record["fixes"].append(
                "stripped the abstract environment nested inside \\abstract{...}"
            )
    record["problems_after"] = incomplete_document_problems(value)
    return value, record


_UNCLOSED_CITE_BRACE_RE = re.compile(
    r"(\\(?:[Pp]arencite|[Tt]extcite|[Aa]utocite|[Cc]ite(?:p|t|alp|alt|author|year)?|nocite)"
    r"\*?(?:\s*\[[^\[\]]*\]){0,2}\s*\{\s*"
    r"[A-Za-z0-9_.:/\-]+(?:\s*,\s*[A-Za-z0-9_.:/\-]+)*\s*)"
    r"([)\]])"
)


def repair_unclosed_citation_braces(tex: str) -> tuple[str, int]:
    r"""Deterministically close citation commands ended with ')' or ']' instead of '}'.

    A model occasionally closes a multi-key ``\parencite{k1, ..., k10`` with
    ``)`` instead of ``}`` (for example ``\parencite{..., key10).``), which
    makes pdflatex die at EOF with ``! File ended while scanning use of
    \blx@citeargs@iii.`` and ``line: None``, producing no PDF.

    Valid BibTeX keys never contain ``)`` or ``]``. When no unmatched opening
    ``(`` (or ``[``) precedes the citation on the same line, the trailing ``)``
    (or ``]``) is a mistyped ``}`` and is replaced with ``}``. When an
    unmatched opening delimiter precedes the citation on the same line (e.g.
    ``(see \parencite{k1, k2).``), ``}`` is inserted immediately before it so
    both the citation group and the outer parenthetical stay balanced.

    Comments and verbatim/bibliography environments are left byte-identical.
    """
    value = str(tex or "")
    if not value or "\\" not in value:
        return value, 0

    lines = value.splitlines(keepends=True)
    out_lines: list[str] = []
    env_stack: list[str] = []
    repaired = 0

    for line in lines:
        # Track verbatim/bibliography environments across lines.
        for env_m in re.finditer(r"\\(begin|end)\s*\{([^{}]*)\}", line):
            kind, env = env_m.group(1), env_m.group(2).strip()
            if kind == "begin":
                env_stack.append(env)
            elif env in env_stack:
                env_stack.remove(env)
        if any(e in _VERBATIM_ENVS or e in _BIBLIOGRAPHY_ENVS for e in env_stack):
            out_lines.append(line)
            continue

        # Split off any unescaped trailing TeX comment.
        comment_m = re.search(r"(?<!\\)%", line)
        code = line if comment_m is None else line[: comment_m.start()]
        comment = "" if comment_m is None else line[comment_m.start() :]
        if "cite" not in code.lower():
            out_lines.append(line)
            continue

        def _fix_match(match: re.Match[str]) -> str:
            nonlocal repaired
            prefix_body = match.group(1)
            closer = match.group(2)
            opener = "(" if closer == ")" else "["
            before = code[: match.start()]
            # Count unmatched opening delimiters on this line before the cite.
            balance = 0
            for ch in before:
                if ch == opener:
                    balance += 1
                elif ch == closer and balance > 0:
                    balance -= 1
            repaired += 1
            if balance > 0:
                return prefix_body + "}" + closer
            return prefix_body + "}"

        new_code = _UNCLOSED_CITE_BRACE_RE.sub(_fix_match, code)
        out_lines.append(new_code + comment)

    return "".join(out_lines), repaired


def compile_and_repair(
    output_dir: str,
    *,
    tex_file: str = "paper.tex",
    compile_fn: Optional[Callable[[str, str], dict[str, Any]]] = None,
    model_fixer: Optional[Callable[[list[dict[str, Any]], str], Optional[str]]] = None,
    variables: Optional[list[str]] = None,
    max_rounds: int = 3,
    log_fn: Optional[Callable[[str], None]] = None,
    pending_display_labels: tuple[str, ...] = (),
) -> RepairResult:
    """Escape, compile, repair, recompile. Returns what is left.

    ``pending_display_labels`` (Phase 1j batch 41; the Writer-stage compile
    only): labels the assembler will place later. A ref to one is kept, not
    deleted, and listed in ``pending_display_refs``; finalize's compile
    passes none, so it prunes every ref still missing after the assembler.

    compile_fn(output_dir, tex_file) lets the caller supply the compiler (the
    sandbox's, in production; pdflatex directly in tests). model_fixer(errors,
    tex) is called at most once, with the errors that survived the
    deterministic round.
    """
    from src.sandbox import compile_latex

    compile_fn = compile_fn or (lambda d, f: compile_latex(d, f))
    tex_path = os.path.join(output_dir, tex_file)

    def log(message: str) -> None:
        if log_fn is not None:
            log_fn(message)

    if not os.path.exists(tex_path):
        # A run whose Writer produced nothing has nothing to compile. That is
        # NOT a LaTeX error -- there is no document to have errors in -- so it
        # is reported separately and the existing INV_LATEX_NO_PDF finding,
        # which is the blocking code for this case, carries it. Returning an
        # error count here would double-report the same fact under a code the
        # owner approved for a different meaning.
        result = RepairResult(errors_before=0, errors_after=0)
        result.remaining = []
        log(f"LaTeX: {tex_file} not found; nothing to compile")
        return result

    with open(tex_path, encoding="utf-8", errors="replace") as fh:
        tex = fh.read()

    # Phase 1i round 3: combining marks and invisible format characters make
    # pdflatex fail with "Unicode character U+0307 not set up for use with
    # LaTeX" (the r3 psy_hsls and ho_psy_efficacy cells). Normalise them out of
    # the manuscript before the first compile; the same repair runs on the
    # bibliography inside sanitize_bib.
    tex, unicode_fixed = normalise_unicode_for_latex(tex)
    if unicode_fixed:
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(tex)
        log(
            "Unicode pass: normalised "
            + str(unicode_fixed)
            + " combining/invisible character(s) before compile"
        )

    # Phase 1i round 2: a model may nest an ``abstract`` environment inside
    # the template's \abstract{...} macro; the release compile then fails with
    # "\begin{abstract} ... ended by \end{document}". The collision is a pure
    # duplication (the macro already supplies the group), so strip it before
    # compiling. A missing \end{document} is a truncated response and is left
    # to the Writer retry / release retry signal, never manufactured here.
    tex, incomplete = repair_incomplete_document(tex)
    if incomplete.get("fixes"):
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(tex)
        log(
            "Incomplete-document pass: "
            + "; ".join(incomplete["fixes"])
            + " (problems after: "
            + ("none" if not incomplete["problems_after"] else "; ".join(incomplete["problems_after"]))
            + ")"
        )

    # V7 deterministic safety net: repair citation commands whose opening '{'
    # was mistyped as ')' or ']' at the end of a key list (which otherwise
    # causes EOF '! File ended while scanning use of \blx@citeargs@iii.').
    tex, cite_braces_fixed = repair_unclosed_citation_braces(tex)
    if cite_braces_fixed:
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(tex)
        log(
            "Citation-brace pass: closed "
            + str(cite_braces_fixed)
            + " unclosed citation command(s)"
        )

    # §2.1.8: refs to labels that do not exist print "??" and were only a
    # warning. Canonicalise existing labels, and delete a sentence whose ref
    # points at nothing. This runs before the escape pass and is recorded.
    tex, deleted_refs = prune_unresolved_refs(
        tex, output_dir, log_fn=log, pending_labels=tuple(pending_display_labels or ())
    )
    if deleted_refs:
        result_deleted_refs = deleted_refs
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(tex)

    # Pipeline vocabulary out, plain scientific language in (§6). Before the
    # escape pass, because the replacements are ordinary text that may need
    # escaping themselves.
    deleted_echoes: list[dict[str, Any]] = []
    try:
        from src.jargon import rewrite_jargon

        rewritten, jargon_changes = rewrite_jargon(tex)
        if jargon_changes:
            tex = rewritten
            with open(tex_path, "w", encoding="utf-8") as fh:
                fh.write(tex)
            log(
                "Jargon pass: "
                + ", ".join(
                    f"{c['count']}x {c['replacement']}" for c in jargon_changes
                )
            )
            # Phase 1j batch 35: a removed sentence is kept where the run
            # keeps its deletions (deleted_sentences), with its text.
            for change in jargon_changes:
                for sentence in change.get("sentences") or []:
                    deleted_echoes.append(
                        {
                            "sentence": " ".join(str(sentence).split())[:500],
                            "reason": (
                                "the Writer's echo of its own instruction "
                                "(" + str(change.get("category") or "") + "), removed whole"
                            ),
                        }
                    )
                    log("Jargon pass: removed the sentence: " + str(sentence)[:300])
    except Exception as exc:  # noqa: BLE001 - a rewrite must not lose a paper
        log(f"Jargon pass skipped: {exc}")

    # Reference keys never contain backslashes: the Writer's blanket escaping
    # must not reach inside them, or hyperref's csname lookup dies.
    tex, keys_fixed = normalize_keys(tex)
    if keys_fixed:
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(tex)
        log(f"Reference-key pass: unescaped {keys_fixed} key(s)")

    if variables:
        tex, wrapped = wrap_variable_names(tex, variables)
        if wrapped:
            with open(tex_path, "w", encoding="utf-8") as fh:
                fh.write(tex)
            log(f"Variable-name pass: {wrapped} bare dataset name(s) wrapped")

    escaped, escape_report = escape_specials(tex)
    if escape_report.total:
        original = tex_path + ".orig-latex"
        if not os.path.exists(original):
            shutil.copyfile(tex_path, original)
        with open(tex_path, "w", encoding="utf-8") as fh:
            fh.write(escaped)
        log(
            f"LaTeX escape pass: {escape_report.total} character(s) escaped "
            f"({escape_report.to_dict()['by_character']})"
        )

    # The bibliography is part of the document: an unescaped & in a title
    # kills the compile at \printbibliography, where the reported line is the
    # one AFTER the command.
    bib_path = os.path.join(output_dir, "references.bib")
    bib_field_edits: list[dict[str, Any]] = []
    if os.path.exists(bib_path):
        with open(bib_path, encoding="utf-8", errors="replace") as fh:
            bib_text = fh.read()
        # Round nine (N10 Part 4 item 1): before the compile, a field the LaTeX
        # setup cannot typeset is replaced by an ASCII transliteration or
        # removed from the entry; every edit is logged and recorded.
        from src.bibliography import sanitise_bib_unicode_fields

        bib_text, bib_field_edits = sanitise_bib_unicode_fields(bib_text)
        for edit in bib_field_edits:
            log(
                "Bibliography field pass: " + str(edit.get("key")) + "."
                + str(edit.get("field")) + " " + str(edit.get("action"))
                + " (" + str(edit.get("detail") or "") + ")"
            )
        sanitized, bib_fixed = sanitize_bib(bib_text)
        if bib_fixed or bib_field_edits:
            with open(bib_path, "w", encoding="utf-8") as fh:
                fh.write(sanitized)
            log(f"Bibliography escape pass: {bib_fixed} character(s) escaped")

    result = RepairResult(escapes=escape_report.total)
    result.pending_display_refs = sorted(
        label for label in set(pending_display_labels or ()) if "\\ref{" + label + "}" in tex
    )
    result.deleted_refs = deleted_refs
    result.deleted_echoes = deleted_echoes
    result.bib_field_edits = bib_field_edits
    log_path = os.path.join(output_dir, tex_file.replace(".tex", ".log"))

    def _compile_and_count() -> list[dict[str, Any]]:
        compile_fn(output_dir, tex_file)
        try:
            with open(log_path, encoding="utf-8", errors="replace") as fh:
                return parse_log_errors(fh.read())
        except OSError:
            return []

    errors = _compile_and_count()
    result.errors_before = len(errors)

    while errors and result.rounds < max_rounds:
        result.rounds += 1
        with open(tex_path, encoding="utf-8", errors="replace") as fh:
            current = fh.read()
        fixed, applied = apply_deterministic_fixes(current, errors)
        if applied:
            with open(tex_path, "w", encoding="utf-8") as fh:
                fh.write(fixed)
            result.deterministic_fixes += len(applied)
            log(f"LaTeX repair round {result.rounds}: {len(applied)} deterministic fix(es)")
            errors = _compile_and_count()
            continue

        if model_fixer is not None and result.model_repairs == 0:
            result.model_repairs += 1
            log(
                f"LaTeX repair round {result.rounds}: deterministic fixes "
                f"exhausted, asking the model for {len(errors)} line(s)"
            )
            before_spans = protected_span_texts(current)
            before_lines = current.splitlines()
            failing_lines = {
                int(e["line"])
                for e in errors
                if isinstance(e.get("line"), int)
            }
            repaired = model_fixer(errors, current)
            rejected_reason = ""
            if not repaired or repaired == current:
                rejected_reason = "model returned no change"
            elif protected_span_texts(repaired) != before_spans:
                rejected_reason = "a protected span changed"
            else:
                after_lines = repaired.splitlines()
                if len(after_lines) != len(before_lines):
                    rejected_reason = (
                        "line count changed, so text outside the failing lines "
                        "was rewritten"
                    )
                else:
                    changed_outside = [
                        index + 1
                        for index, (a, b) in enumerate(zip(before_lines, after_lines))
                        if a != b and (index + 1) not in failing_lines
                    ]
                    if changed_outside:
                        rejected_reason = (
                            "text outside the failing lines changed: lines "
                            + ", ".join(map(str, changed_outside[:8]))
                        )
            if rejected_reason:
                # Revert immediately: the candidate was never written.
                result.model_repair_rejected = 1
                log(f"LaTeX model repair REJECTED: {rejected_reason}")
                break

            with open(tex_path, "w", encoding="utf-8") as fh:
                fh.write(repaired)
            new_errors = _compile_and_count()
            # The Phase 1b 15 -> 40 case: a repair that increases the error
            # count is not a repair. Restore the pre-repair document, compile
            # it so the PDF matches the source, and stop.
            if len(new_errors) >= len(errors):
                with open(tex_path, "w", encoding="utf-8") as fh:
                    fh.write(current)
                _compile_and_count()
                result.model_repair_rejected = 1
                log(
                    "LaTeX model repair REJECTED: error count did not fall "
                    f"({len(errors)} -> {len(new_errors)}); reverted"
                )
                errors = _compile_and_count()
                break
            log(
                "LaTeX model repair accepted: "
                f"{len(errors)} -> {len(new_errors)} error(s)"
            )
            errors = new_errors
            continue
        break

    result.remaining = errors
    result.errors_after = len(errors)
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            log_text = fh.read()
    except OSError:
        log_text = ""
    unresolved = parse_log_unresolved(log_text)
    result.unresolved_references = unresolved["references"]
    result.unresolved_citations = unresolved["citations"]

    # The PDF is the artifact a reader sees. Check it, not just the exit code.
    try:
        from src.pdf_integrity import check_pdf, key_prefixes

        pdf_path = os.path.join(output_dir, tex_file.replace(".tex", ".pdf"))
        prefixes = key_prefixes(_numbers_key_prefixes(output_dir))
        checked = check_pdf(pdf_path, log_path=log_path, prefixes=prefixes)
        result.pdf_integrity = checked.to_dict()
        if checked.raw_keys:
            log(
                "PDF integrity: "
                f"{checked.raw_key_occurrences} raw key string(s) in the PDF "
                f"({len(checked.raw_keys)} distinct): "
                + ", ".join(checked.raw_keys[:5])
            )
        if checked.placeholder_refs:
            log(f"PDF integrity: {checked.placeholder_refs} '??' marker(s)")
        if result.reference_errors:
            log(
                "PDF integrity: "
                f"{len(result.unresolved_references)} undefined reference(s), "
                f"{len(result.unresolved_citations)} undefined citation(s)"
            )
    except Exception as exc:  # noqa: BLE001 - a check may not lose a paper
        result.pdf_integrity = {
            "ok": False,
            "text_extraction_error": f"{type(exc).__name__}: {exc}",
        }
        log(f"PDF integrity check failed to run: {exc}")

    log(
        f"LaTeX after repair: {result.errors_after} error(s) remain "
        f"({result.errors_before} before repair, {result.rounds} round(s)); "
        f"{result.reference_errors} unresolved reference/citation"
    )
    return result
