"""The fix trial (2026-11-15): a reference's typographic character that
pdflatex refuses is spelled the typewriter's way before the compile.

Dev round 102's x1mtheff_itr was a finished paper blocked at release by one
LaTeX error, "Unicode character (U+2032) not set up for use with LaTeX": a
reference the run had fetched spelled "university's" with a prime in its
title. The bibliography's field pass knew letters of other scripts and left
punctuation to the escape pass, which knows the combining marks; the template
declares the curly quotes and the dashes. Now the field pass spells a prime
as an apostrophe, a reversed prime as a grave accent, the minus sign as a
hyphen and a Unicode space as a space, in every field but an identifier, and
records the edit. Synthetic entries; no model call, no paid call.
"""
from __future__ import annotations

import shutil
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bibliography import (  # noqa: E402
    _BIB_TYPEWRITER_SPELLINGS,
    entry_completeness,
    sanitise_bib_unicode_fields,
    typewriter_spelling,
)
from src.latex_repair import (  # noqa: E402
    DECLARED_UNICODE_TEMPLATE_CHARS,
    compile_and_repair,
    parse_log_errors,
)

PRIME = "\u2032"
ACTION = "typographic character(s) given their typewriter spelling"

#: The shape of the recorded entry: a fetched title with a prime for an
#: apostrophe. The words are not the recorded reference's.
BIB = (
    "@article{key1,\n"
    "  author    = {Kim, Dong-Ryool},\n"
    "  title     = {The school" + PRIME + "s part in a student" + PRIME + "s choice},\n"
    "  year      = {2023},\n"
    "  journal   = {A Journal},\n"
    "  doi       = {10.1000/x},\n"
    "}\n"
)

#: Every Unicode space but the ASCII one and the no-break space.
UNICODE_SPACES = [
    chr(code)
    for code in range(0x80, 0x3100)
    if unicodedata.category(chr(code)) == "Zs" and code != 0x00A0
]


def test_the_recorded_shape_a_prime_in_a_title_becomes_an_apostrophe() -> None:
    text, edits = sanitise_bib_unicode_fields(BIB)
    assert PRIME not in text
    assert "  title     = {The school's part in a student's choice}," in text
    assert edits == [
        {"key": "key1", "field": "title", "action": ACTION, "detail": "U+2032"}
    ]
    # Every other line is the same.
    before, after = BIB.splitlines(), text.splitlines()
    assert len(before) == len(after)
    assert [a for a, b in zip(before, after) if a != b] == [before[2]]


@pytest.mark.parametrize("char,spelling", sorted(_BIB_TYPEWRITER_SPELLINGS.items()))
def test_each_character_of_the_table_gets_its_spelling(char: str, spelling: str) -> None:
    assert spelling.isascii() and spelling
    assert typewriter_spelling("a" + char + "b") == ("a" + spelling + "b", [char])
    bib = "@article{k,\n  title = {a" + char + "b},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  title = {a" + spelling + "b}," in text
    assert edits[0]["action"] == ACTION
    assert edits[0]["detail"] == "U+" + format(ord(char), "04X")


def test_the_table_holds_no_character_the_template_declares_and_no_letter() -> None:
    for char in _BIB_TYPEWRITER_SPELLINGS:
        assert char not in DECLARED_UNICODE_TEMPLATE_CHARS
        assert unicodedata.category(char)[0] != "L"


def test_there_are_unicode_spaces_to_test() -> None:
    assert "\u2009" in UNICODE_SPACES and "\u202f" in UNICODE_SPACES
    assert "\u3000" in UNICODE_SPACES and len(UNICODE_SPACES) >= 15


@pytest.mark.parametrize("space", UNICODE_SPACES)
def test_a_unicode_space_becomes_a_space(space: str) -> None:
    assert typewriter_spelling("p" + space + "< .05") == ("p < .05", [space])
    bib = "@article{k,\n  journal = {Revue" + space + ": cahiers},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  journal = {Revue : cahiers}," in text
    assert edits == [
        {
            "key": "k",
            "field": "journal",
            "action": ACTION,
            "detail": "U+" + format(ord(space), "04X"),
        }
    ]


#: A line separator, a paragraph separator, and the other characters
#: str.splitlines takes for the end of a line (not the line feed, not the
#: carriage return).
LINE_ENDERS = [chr(code) for code in (0x2028, 0x2029, 0x0B, 0x0C, 0x1C, 0x1D, 0x1E, 0x85)]
#: Invisible format characters (category Cf) this pass removes: direction
#: marks, the word joiner, the invisible operators, the Arabic letter mark.
INVISIBLE = [chr(code) for code in (
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064,
    0x2066, 0x2067, 0x2068, 0x2069, 0x061C,
)]
#: Left alone: the soft hyphen, which pdflatex sets, and what the escape pass
#: already removes (a zero-width space, a byte-order mark, a combining dot).
LEFT_ALONE = [chr(code) for code in (0x00AD, 0x200B, 0x200D, 0xFEFF, 0x0307)]


@pytest.mark.parametrize("ender", LINE_ENDERS)
def test_a_line_ending_character_in_a_value_is_a_space_and_the_field_stays_one(ender: str) -> None:
    """The review's case: with str.splitlines the value was cut in two, no rule
    read either half, and the prime beside it stayed."""
    bib = "@article{k,\n  title = {a" + PRIME + "b" + ender + "c},\n  year = {2023},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert text == "@article{k,\n  title = {a'b c},\n  year = {2023},\n}\n"
    assert edits == [
        {
            "key": "k",
            "field": "title",
            "action": ACTION,
            "detail": "U+2032, U+" + format(ord(ender), "04X"),
        }
    ]


@pytest.mark.parametrize("char", INVISIBLE)
def test_an_invisible_format_character_is_removed(char: str) -> None:
    assert unicodedata.category(char) == "Cf"
    assert typewriter_spelling("a" + char + "b") == ("ab", [char])
    bib = "@article{k,\n  title = {a" + char + "b},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  title = {ab}," in text
    assert edits[0]["action"] == ACTION
    assert edits[0]["detail"] == "U+" + format(ord(char), "04X")


@pytest.mark.parametrize("char", LEFT_ALONE)
def test_what_pdflatex_sets_or_the_escape_pass_removes_is_left_alone(char: str) -> None:
    assert typewriter_spelling("a" + char + "b") == ("a" + char + "b", [])
    bib = "@article{k,\n  title = {a" + char + "b},\n}\n"
    assert sanitise_bib_unicode_fields(bib) == (bib, [])


@pytest.mark.parametrize(
    "bib",
    [
        BIB.replace(PRIME, "'"),
        BIB.replace(PRIME, "'").replace("\n", "\r\n"),          # carriage returns
        BIB.replace(PRIME, "'").rstrip("\n"),                   # no final line feed
        BIB.replace(PRIME, "'") + "\n\n",                       # blank lines at the end
        "% a comment\x0c\n" + BIB.replace(PRIME, "'"),          # a form feed outside a field
        "",
        "\n",
    ],
)
def test_a_text_with_nothing_to_do_comes_back_byte_for_byte(bib: str) -> None:
    assert sanitise_bib_unicode_fields(bib) == (bib, [])


def test_the_no_break_space_is_left_to_the_escape_pass() -> None:
    bib = "@article{k,\n  title = {A\u00a0title},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert text == bib
    assert edits == []


@pytest.mark.parametrize(
    "value",
    [
        "A study of things",
        "E\u011fitimde ve Psikolojide \u00d6lme",          # Latin letters
        "The school\u2019s \u201cpart\u201d",              # curly quotes
        "K\u201312 and K\u201412 and K\u201012",           # en dash, em dash, hyphen
        "Ngu" + "y\u1ec5n \u00a7 3 \u2026",                # declared in the template
        "R\u00b2 \u00d7 2 \u00b1 1",                       # set by the encoding
        "It's a `quoted' title - with a hyphen",           # ASCII already
    ],
)
def test_what_pdflatex_sets_is_untouched(value: str) -> None:
    assert typewriter_spelling(value) == (value, [])
    bib = "@article{k,\n  title = {" + value + "},\n}\n"
    assert sanitise_bib_unicode_fields(bib) == (bib, [])


@pytest.mark.parametrize(
    "value",
    [
        "\\url{https://example.org/a" + PRIME + "b}",
        "https://example.org/a" + PRIME + "b",
        "Retrieved from www.example.org/a" + PRIME + "b",
        "\\href{x" + PRIME + "y}{text}",
    ],
)
def test_a_howpublished_that_holds_a_link_is_kept_byte_for_byte(value: str) -> None:
    bib = "@misc{k,\n  howpublished = {" + value + "},\n}\n"
    assert sanitise_bib_unicode_fields(bib) == (bib, [])


def test_a_howpublished_that_is_plain_text_is_respelled() -> None:
    """The review's case: skipping the field whole left a prime in "The
    school's report", and the compile refused it."""
    bib = "@misc{k,\n  howpublished = {The school" + PRIME + "s report},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  howpublished = {The school's report}," in text
    assert [edit["field"] for edit in edits] == ["howpublished"]


#: A Windows-1252 quotation mark or dash that was read as Latin-1.
CP1252 = {0x91: "`", 0x92: "'", 0x93: "``", 0x94: "''", 0x96: "--", 0x97: "---"}


@pytest.mark.parametrize("code,spelling", sorted(CP1252.items()))
def test_a_windows_quotation_mark_read_as_latin_1_is_spelled_as_that_mark(code: int, spelling: str) -> None:
    char = chr(code)
    assert unicodedata.category(char) == "Cc"
    assert _BIB_TYPEWRITER_SPELLINGS[char] == spelling
    bib = "@article{k,\n  title = {university" + char + "s},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  title = {university" + spelling + "s}," in text
    assert edits[0]["detail"] == "U+" + format(code, "04X")


@pytest.mark.parametrize("code", [0x00, 0x08, 0x1B, 0x1F, 0x7F, 0x80, 0x81, 0x90, 0x9F])
def test_another_control_character_is_removed(code: int) -> None:
    char = chr(code)
    assert unicodedata.category(char) == "Cc" and char not in _BIB_TYPEWRITER_SPELLINGS
    assert typewriter_spelling("a" + char + "b") == ("ab", [char])
    bib = "@article{k,\n  title = {a" + char + "b},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  title = {ab}," in text
    assert edits[0]["detail"] == "U+" + format(code, "04X")


def test_a_tab_and_every_printable_ascii_character_are_left_alone() -> None:
    value = "".join(chr(code) for code in range(0x20, 0x7F) if chr(code) not in "{}") + chr(9)
    assert typewriter_spelling(value) == (value, [])


def test_a_file_with_carriage_returns_only_is_read() -> None:
    bib = BIB.replace("\n", "\r")
    text, edits = sanitise_bib_unicode_fields(bib)
    assert PRIME not in text and "\n" not in text
    assert text == BIB.replace(PRIME, "'").replace("\n", "\r")
    assert len(edits) == 1


def test_an_edited_line_keeps_its_own_line_ending() -> None:
    bib = BIB.replace("\n", "\r\n")
    text, edits = sanitise_bib_unicode_fields(bib)
    assert text == BIB.replace(PRIME, "'").replace("\n", "\r\n")
    assert len(edits) == 1
    # A removed field takes its line ending with it.
    arabic = "".join(chr(code) for code in (0x0645, 0x062C, 0x0644, 0x0629))
    bib = "@article{k,\r\n  journal = {" + arabic + "},\r\n  note = {x},\r\n}\r\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert text == "@article{k,\r\n  note = {x},\r\n}\r\n"
    assert [edit["action"] for edit in edits] == ["removed (no ASCII transliteration)"]


@pytest.mark.parametrize("field", ["doi", "url", "eprint", "urldate", "isbn", "file", "doi-url"])
def test_an_identifier_or_a_field_kept_byte_for_byte_is_never_respelled(field: str) -> None:
    bib = "@article{k,\n  " + field + " = {10.1000/a" + PRIME + "b\u2009c\u2212d},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert text == bib
    assert edits == []


@pytest.mark.parametrize("field", ["title", "author", "year", "journal", "note", "publisher"])
def test_every_other_field_is_respelled_identity_fields_included(field: str) -> None:
    bib = "@article{k,\n  " + field + " = {a" + PRIME + "b},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  " + field + " = {a'b}," in text
    assert [edit["field"] for edit in edits] == [field]


def test_several_characters_in_one_field_are_one_edit_in_source_order() -> None:
    bib = "@article{k,\n  title = {5" + PRIME + "\u2009to\u20093\u2033 and " + PRIME + "\u2212},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  title = {5' to 3'' and '-}," in text
    assert len(edits) == 1
    assert edits[0]["detail"] == "U+2032, U+2009, U+2033, U+2212"


def test_a_field_with_a_prime_and_a_letter_of_another_script_gets_both_rules() -> None:
    arabic = "\u0645\u062c\u0644\u0629"
    # Not an identity field: respelled, then removed for the letters.
    bib = "@article{k,\n  journal = {a" + PRIME + "b " + arabic + "},\n  note = {x},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "journal" not in text and "note = {x}" in text
    assert [edit["action"] for edit in edits] == [ACTION, "removed (no ASCII transliteration)"]
    # A fullwidth letter beside a prime: respelled, then transliterated.
    bib = "@article{k,\n  note = {a" + PRIME + "b \uff21},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  note = {a'b A}," in text
    assert [edit["action"] for edit in edits] == [ACTION, "replaced by ASCII transliteration"]
    # An identity field: respelled, and the letters stay for the completeness gate.
    bib = "@article{k,\n  title = {a" + PRIME + "b " + arabic + "},\n}\n"
    text, edits = sanitise_bib_unicode_fields(bib)
    assert "  title = {a'b " + arabic + "}," in text
    assert [edit["action"] for edit in edits] == [ACTION]


def test_the_completeness_gate_reads_a_prime_as_before() -> None:
    """The gate is not changed: a prime never made an entry incomplete, and the
    respelled title does not either."""
    fields = {
        "author": "Kim, Dong-Ryool",
        "title": "The school" + PRIME + "s part",
        "year": "2023",
        "journal": "J",
    }
    assert entry_completeness({"key": "k", "fields": fields})["complete"] is True
    fields["title"] = typewriter_spelling(fields["title"])[0]
    assert entry_completeness({"key": "k", "fields": fields})["complete"] is True


def test_a_line_that_is_no_one_line_field_is_left_alone() -> None:
    bib = (
        "% a comment with " + PRIME + "\n"
        "@article{k,\n"
        "  title = {first line " + PRIME + "\n"
        "           second line},\n"
        "}\n"
    )
    assert sanitise_bib_unicode_fields(bib) == (bib, [])


def test_compile_and_repair_writes_and_records_the_respelling(tmp_path: Path) -> None:
    """The file is written even when the escape pass itself has nothing to do."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "paper.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\nText.\n\\end{document}\n",
        encoding="utf-8",
    )
    (run / "references.bib").write_text(BIB, encoding="utf-8")
    messages: list[str] = []
    result = compile_and_repair(
        str(run), compile_fn=lambda directory, name: {"returncode": 0},
        log_fn=messages.append,
    )
    written = (run / "references.bib").read_text(encoding="utf-8")
    assert PRIME not in written
    assert "The school's part in a student's choice" in written
    assert result.bib_field_edits == [
        {"key": "key1", "field": "title", "action": ACTION, "detail": "U+2032"}
    ]
    assert result.to_dict()["bib_field_edits"] == result.bib_field_edits
    assert any(
        "Bibliography field pass: key1.title " + ACTION + " (U+2032)" in message
        for message in messages
    )


def _compile_document(folder: Path, bib: str, sanitise: bool) -> list[dict]:
    """A small apa7 document that cites key1, compiled with this host's
    pdflatex and biber; returns the log's errors."""
    template = (ROOT / "templates" / "paper_template_journal.tex").read_text(encoding="utf-8")
    lines = template.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("\\documentclass"))
    last = max(i for i, line in enumerate(lines) if line.startswith("\\DeclareUnicodeCharacter"))
    folder.mkdir()
    (folder / "paper.tex").write_text(
        "\n".join(lines[first:last + 1])
        + "\n\\usepackage[style=apa,backend=biber]{biblatex}\n"
        "\\addbibresource{references.bib}\n"
        "\\title{t}\\shorttitle{t}\\author{a}\\affiliation{x}\n"
        "\\begin{document}\n\\maketitle\nText \\parencite{key1}.\n"
        "\\printbibliography\n\\end{document}\n",
        encoding="utf-8",
    )
    if sanitise:
        bib, _edits = sanitise_bib_unicode_fields(bib)
    (folder / "references.bib").write_text(bib, encoding="utf-8")
    from src.sandbox import compile_latex

    compile_latex(str(folder), "paper.tex")
    return parse_log_errors((folder / "paper.log").read_text(encoding="utf-8", errors="replace"))


def test_a_real_compile_refuses_the_prime_and_sets_the_respelled_title(tmp_path: Path) -> None:
    if shutil.which("pdflatex") is None or shutil.which("biber") is None:
        pytest.skip("pdflatex/biber are not installed on this host")
    refused = _compile_document(tmp_path / "before", BIB, sanitise=False)
    assert any("U+2032" in str(error) for error in refused), refused
    assert _compile_document(tmp_path / "after", BIB, sanitise=True) == []
    assert (tmp_path / "after" / "paper.pdf").is_file()


def test_a_real_compile_sets_every_spelling_and_a_respelled_space(tmp_path: Path) -> None:
    if shutil.which("pdflatex") is None or shutil.which("biber") is None:
        pytest.skip("pdflatex/biber are not installed on this host")
    title = "A " + " and ".join("x" + char + "y" for char in sorted(_BIB_TYPEWRITER_SPELLINGS))
    title += " and p" + chr(0x2009) + "<" + chr(0x202F) + ".05"
    # A word joiner and a direction mark, which are refused too, and a line
    # separator inside the value.
    title += " and w" + chr(0x2060) + "j and d" + chr(0x202A) + "m and l" + chr(0x2028) + "s"
    # A Windows-1252 apostrophe read as Latin-1, refused as well.
    title += " and university" + chr(0x92) + "s"
    bib = BIB.replace("The school" + PRIME + "s part in a student" + PRIME + "s choice", title)
    assert title in bib
    refused = _compile_document(tmp_path / "before", bib, sanitise=False)
    named = {code for error in refused for code in _codes(str(error))}
    assert {"U+" + format(ord(char), "04X") for char in _BIB_TYPEWRITER_SPELLINGS} <= named
    assert {"U+2009", "U+202F", "U+2060", "U+202A", "U+0092"} <= named
    assert _compile_document(tmp_path / "after", bib, sanitise=True) == []


def _codes(text: str) -> set[str]:
    import re

    return {"U+" + code.upper() for code in re.findall(r"U\+([0-9A-Fa-f]{4,6})", text)}
