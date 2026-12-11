"""Documentation reader and host-side passage verifier (Phase 1j batch 59, J9).

Reads dataset technical documentation in the host with ZERO third-party
package installs:
- PDF (``.pdf``) via ``pdftotext`` (preserving ``\\f`` form-feed page breaks
  so ``pages[p - 1]`` is exact 1-based PDF page ``p``);
- Excel codebooks (``.xlsx``) via Python stdlib ``zipfile`` and
  ``xml.etree.ElementTree`` (zero ``openpyxl`` dependency);
- Plain text / Markdown (``.txt``, ``.md``, ``.rst``) as UTF-8 (Latin-1
  fallback).

Never writes into any data folder and never opens archives other than ``.xlsx``
OOXML containers. Every design claim cited by the dataset stage is verified by
:func:`verify_passage` against the exact cited page or sheet under one stated
normalization:

1. Unicode NFKC; soft hyphen (``\\u00ad``) removed; Unicode dashes and minus
   (``\\u2010``-``\\u2015``, ``\\u2212``) folded to ``-``; curly quotes to ASCII;
   non-breaking space to ASCII space.
2. Line-wrap de-hyphenation: ``([A-Za-z])-\\s*\\n\\s*([A-Za-z]) -> \\1\\2``.
   Note (C3): this intentionally merges genuine hyphenated compounds broken
   across a PDF line wrap (for example, ``Fay-\\nmodified`` -> ``faymodified``),
   matching standard PDF word-wrap de-hyphenation; :func:`verify_passage`
   additionally falls back to folding exact page-wrapped ``(left, right)``
   hyphen pairs when a cited passage unwraps ``-\\n`` into ``-``.
3. All whitespace runs collapsed to a single ASCII space and ends stripped.
4. Case-folded via ``str.casefold()``.

For ``.xlsx`` workbooks, 1-based row numbers are kept strictly in structured
metadata and are NEVER injected into the searchable sheet text checked by
:func:`verify_passage`, preventing multi-row passage breakage and row-number
spoofing of numeric counts.

Formula fallback (``formula_rendered_non_text: true``) applies ONLY to
non-variable, non-count formula parameters (such as Fay's factor or variance
formula wording) when genuine math/extraction-failure cues appear on the cited
page. Variable names and numeric counts (replicate counts, plausible-value
counts) are NEVER exempted by the formula rule.
"""
from __future__ import annotations

import hashlib
import os
import posixpath
import re
import shutil
import subprocess
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "DocumentReadError",
    "MIN_PASSAGE_CHARS",
    "MAX_PASSAGE_CHARS",
    "MAX_XLSX_ROWS_PER_SHEET",
    "MAX_XLSX_UNCOMPRESSED_BYTES",
    "PDF_TIMEOUT_SECONDS",
    "SUPPORTED_DOC_SUFFIXES",
    "DocUnit",
    "LoadedDocument",
    "DocumentCorpus",
    "PassageCheckResult",
    "normalize_passage_text",
    "load_document",
    "load_documents",
    "verify_passage",
    "search_docs",
]

MIN_PASSAGE_CHARS = 12
MAX_PASSAGE_CHARS = 1200
MAX_XLSX_ROWS_PER_SHEET = 50_000
MAX_XLSX_UNCOMPRESSED_BYTES = 200_000_000
PDF_TIMEOUT_SECONDS = 120

SUPPORTED_DOC_SUFFIXES: frozenset[str] = frozenset(
    {".pdf", ".xlsx", ".txt", ".md", ".rst"}
)

_DASH_TRANSLATE = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\u00ad": "",
    }
)
_LINE_WRAP_HYPHEN_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_WORD_WRAP_HYPHEN_RE = re.compile(r"([A-Za-z0-9_]*[A-Za-z])-\s*\n\s*([A-Za-z][A-Za-z0-9_]*)")
_WHITESPACE_RE = re.compile(r"\s+")
_CELL_REF_COL_RE = re.compile(r"^([A-Za-z]+)")
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+)(?![A-Za-z0-9_])"
)
# Genuine PDF formula / math-extraction-failure cues (deliberately excludes
# bare '=' or '(1)' so ordinary prose pages cannot trigger formula fallback).
_FORMULA_CUE_RE = re.compile(
    r"[\u2200-\u22ff\u0391-\u03c9\ufffd\ue000-\uf8ff]"
    r"|\b(?:Eq\.|Equation\s+\d+|Var\s*\(|SE\s*\()"
    r"|(?<!\w)\(\d+\.\d+\)(?!\w)"
)

_UNIT_WORDS = (
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)
_TENS_WORDS = (
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_INT_TO_WORDS: dict[int, tuple[str, ...]] = {
    2: ("two",),
    3: ("three",),
    4: ("four",),
    5: ("five",),
    6: ("six",),
    7: ("seven",),
    8: ("eight",),
    9: ("nine",),
    10: ("ten",),
    11: ("eleven",),
    12: ("twelve",),
    13: ("thirteen",),
    14: ("fourteen",),
    15: ("fifteen",),
    16: ("sixteen",),
    17: ("seventeen",),
    18: ("eighteen",),
    19: ("nineteen",),
    20: ("twenty",),
    30: ("thirty",),
    40: ("forty",),
    50: ("fifty",),
    60: ("sixty",),
    70: ("seventy",),
    80: ("eighty",),
    90: ("ninety",),
    100: ("one hundred", "hundred"),
}


class DocumentReadError(ValueError):
    """A documentation file could not be read cleanly."""


@dataclass(frozen=True)
class DocUnit:
    """One searchable unit of a document: a 1-based PDF/text page or an XLSX sheet."""

    kind: str  # "page" | "sheet"
    index: int  # 1-based page number or 1-based sheet order
    locator: int | str  # 1-based int for page, sheet name str for sheet
    text: str
    normalized: str
    row_numbers: tuple[int, ...] = ()
    truncated: bool = False


@dataclass(frozen=True)
class LoadedDocument:
    """One loaded technical document or codebook."""

    path: str
    name: str  # basename
    rel_name: str  # caller-provided relative/display name
    kind: str  # "pdf" | "xlsx" | "text"
    sha256: str
    units: tuple[DocUnit, ...]
    truncated: bool = False

    @property
    def num_pages(self) -> int:
        return len(self.units)

    @property
    def sheet_names(self) -> tuple[str, ...]:
        if self.kind != "xlsx":
            return ()
        return tuple(str(u.locator) for u in self.units)

    def get_page(self, page: int) -> DocUnit | None:
        if self.kind == "xlsx":
            return None
        if isinstance(page, bool) or not isinstance(page, int):
            return None
        if 1 <= page <= len(self.units):
            return self.units[page - 1]
        return None

    def get_sheet(self, sheet: str) -> DocUnit | None:
        if self.kind != "xlsx" or not isinstance(sheet, str):
            return None
        for unit in self.units:
            if unit.locator == sheet:
                return unit
        return None


@dataclass(frozen=True)
class DocumentCorpus:
    """A set of loaded documents with unambiguous name resolution."""

    documents: tuple[LoadedDocument, ...]
    ambiguous_basenames: frozenset[str] = field(default_factory=frozenset)

    def hashes(self) -> dict[str, str]:
        return {doc.rel_name: doc.sha256 for doc in self.documents}

    def resolve(self, name: str) -> tuple[LoadedDocument | None, str | None]:
        """Resolve *name* to one document, or ``(None, reason)`` if missing/ambiguous."""
        if not isinstance(name, str) or not name.strip():
            return None, "citation names no document"
        target = name.strip()
        norm_target = target.replace("\\", "/")
        exact_rel = [
            d
            for d in self.documents
            if d.rel_name.replace("\\", "/") == norm_target
            or d.path.replace("\\", "/") == norm_target
        ]
        if len(exact_rel) == 1:
            return exact_rel[0], None
        if len(exact_rel) > 1:
            return None, f"document reference {name!r} is ambiguous"
        if target in self.ambiguous_basenames:
            return (
                None,
                f"document basename {target!r} matches multiple loaded documents; "
                "cite the relative path instead",
            )
        by_base = [d for d in self.documents if d.name == target]
        if len(by_base) == 1:
            return by_base[0], None
        if len(by_base) > 1:
            return (
                None,
                f"document basename {target!r} matches multiple loaded documents; "
                "cite the relative path instead",
            )
        return None, f"cited document {name!r} is not among the loaded documentation files"


@dataclass(frozen=True)
class PassageCheckResult:
    """Outcome of verifying one model citation against the loaded corpus."""

    ok: bool
    reason: str = ""
    document: str = ""
    locator: int | str | None = None
    formula_fallback_used: bool = False
    missing_tokens: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "document": self.document,
            "locator": self.locator,
            "formula_fallback_used": self.formula_fallback_used,
            "missing_tokens": list(self.missing_tokens),
        }


def normalize_passage_text(text: Any) -> str:
    """Apply the stated Batch 59 normalization to *text*."""
    raw = str(text or "")
    s = unicodedata.normalize("NFKC", raw)
    s = s.translate(_DASH_TRANSLATE)
    s = _LINE_WRAP_HYPHEN_RE.sub(r"\1\2", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s.casefold()


def _find_pdftotext() -> str:
    preferred = "/opt/homebrew/bin/pdftotext"
    if os.path.isfile(preferred) and os.access(preferred, os.X_OK):
        return preferred
    found = shutil.which("pdftotext")
    if found:
        return found
    raise DocumentReadError(
        "pdftotext binary not found (checked /opt/homebrew/bin/pdftotext and PATH)"
    )


def _run_pdftotext(path: Path) -> str:
    binary = _find_pdftotext()
    resolved = str(path.resolve())
    try:
        proc = subprocess.run(
            [binary, "-enc", "UTF-8", resolved, "-"],
            capture_output=True,
            text=True,
            timeout=PDF_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise DocumentReadError(
            f"pdftotext timed out after {PDF_TIMEOUT_SECONDS}s reading {path.name}"
        ) from exc
    except OSError as exc:
        raise DocumentReadError(
            f"pdftotext could not run on {path.name} ({type(exc).__name__})"
        ) from exc
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        tail = err[-1][:200] if err else f"exit code {proc.returncode}"
        raise DocumentReadError(f"pdftotext failed on {path.name}: {tail}")
    return proc.stdout


def _read_pdf(path: Path) -> tuple[tuple[DocUnit, ...], bool]:
    raw_out = _run_pdftotext(path)
    pages = raw_out.split("\f")
    # pdftotext appends a single trailing \f after the final page.
    if len(pages) > 1 and pages[-1] == "":
        pages.pop()
    units = tuple(
        DocUnit(
            kind="page",
            index=i,
            locator=i,
            text=page_text,
            normalized=normalize_passage_text(page_text),
        )
        for i, page_text in enumerate(pages, start=1)
    )
    return units, False


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _resolve_zip_target(target: str) -> str:
    cleaned = str(target or "").replace("\\", "/")
    if cleaned.startswith("/"):
        norm = posixpath.normpath(cleaned.lstrip("/"))
    else:
        norm = posixpath.normpath(posixpath.join("xl", cleaned))
    if norm.startswith("..") or norm.startswith("/"):
        raise DocumentReadError(f"invalid workbook relationship target: {target!r}")
    return norm


def _read_xlsx_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    strings: list[str] = []
    with zf.open("xl/sharedStrings.xml") as fh:
        for _ev, elem in ET.iterparse(fh, events=("end",)):
            if _local_name(elem.tag) == "si":
                parts: list[str] = []
                for child in elem.iter():
                    if _local_name(child.tag) == "t" and child.text:
                        parts.append(child.text)
                strings.append("".join(parts))
                elem.clear()
    return strings


def _read_xlsx_sheets_meta(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    names = set(zf.namelist())
    if "xl/workbook.xml" not in names or "xl/_rels/workbook.xml.rels" not in names:
        raise DocumentReadError("xlsx workbook is missing workbook.xml or its relationships")
    rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rid_to_target: dict[str, str] = {}
    for rel in rels_root:
        if _local_name(rel.tag) != "Relationship":
            continue
        rid = rel.attrib.get("Id")
        target = rel.attrib.get("Target")
        if rid and target:
            rid_to_target[rid] = _resolve_zip_target(target)
    wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
    sheets: list[tuple[str, str]] = []
    for elem in wb_root.iter():
        if _local_name(elem.tag) != "sheet":
            continue
        sheet_name = elem.attrib.get("name")
        rid = None
        for attr_key, attr_val in elem.attrib.items():
            if _local_name(attr_key) == "id":
                rid = attr_val
                break
        if sheet_name and rid and rid in rid_to_target:
            target_path = rid_to_target[rid]
            if target_path in names:
                sheets.append((sheet_name, target_path))
    return sheets


def _read_xlsx(path: Path) -> tuple[tuple[DocUnit, ...], bool]:
    try:
        zf = zipfile.ZipFile(path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise DocumentReadError(
            f"{path.name} is not a readable .xlsx archive ({type(exc).__name__})"
        ) from exc
    with zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > MAX_XLSX_UNCOMPRESSED_BYTES:
            raise DocumentReadError(
                f"{path.name} uncompressed archive size ({total_uncompressed:,} bytes) "
                f"exceeds limit ({MAX_XLSX_UNCOMPRESSED_BYTES:,} bytes)"
            )
        try:
            shared = _read_xlsx_shared_strings(zf)
            sheets_meta = _read_xlsx_sheets_meta(zf)
        except ET.ParseError as exc:
            raise DocumentReadError(f"{path.name} contains invalid XML: {exc}") from exc

        units: list[DocUnit] = []
        any_truncated = False
        for sheet_idx, (sheet_name, sheet_path) in enumerate(sheets_meta, start=1):
            lines: list[str] = []
            row_nums: list[int] = []
            truncated = False
            row_counter = 0
            try:
                with zf.open(sheet_path) as fh:
                    for _ev, elem in ET.iterparse(fh, events=("end",)):
                        if _local_name(elem.tag) != "row":
                            continue
                        row_counter += 1
                        if row_counter > MAX_XLSX_ROWS_PER_SHEET:
                            truncated = True
                            any_truncated = True
                            elem.clear()
                            break
                        raw_r = elem.attrib.get("r")
                        try:
                            row_num = int(raw_r) if raw_r else row_counter
                        except ValueError:
                            row_num = row_counter
                        cells_by_col: dict[int, str] = {}
                        next_col = 0
                        for cell in elem:
                            if _local_name(cell.tag) != "c":
                                continue
                            ref = cell.attrib.get("r", "")
                            col_match = _CELL_REF_COL_RE.match(ref)
                            if col_match:
                                col_idx = _col_letters_to_index(col_match.group(1))
                            else:
                                col_idx = next_col
                            next_col = col_idx + 1
                            ctype = cell.attrib.get("t", "")
                            value = ""
                            if ctype == "s":
                                v_el = next((ch for ch in cell if _local_name(ch.tag) == "v"), None)
                                if v_el is not None and v_el.text is not None:
                                    try:
                                        s_idx = int(v_el.text.strip())
                                        value = shared[s_idx] if 0 <= s_idx < len(shared) else ""
                                    except ValueError:
                                        value = ""
                            elif ctype == "inlineStr":
                                is_parts = [
                                    ch.text
                                    for ch in cell.iter()
                                    if _local_name(ch.tag) == "t" and ch.text
                                ]
                                value = "".join(is_parts)
                            elif ctype == "b":
                                v_el = next((ch for ch in cell if _local_name(ch.tag) == "v"), None)
                                value = "TRUE" if (v_el is not None and v_el.text == "1") else "FALSE"
                            else:
                                v_el = next((ch for ch in cell if _local_name(ch.tag) == "v"), None)
                                if v_el is not None and v_el.text is not None:
                                    value = v_el.text
                            if value != "":
                                cells_by_col[col_idx] = value
                        if cells_by_col:
                            max_col = max(cells_by_col)
                            row_vals = [cells_by_col.get(i, "") for i in range(max_col + 1)]
                            lines.append("\t".join(row_vals))
                            row_nums.append(row_num)
                        elem.clear()
            except ET.ParseError as exc:
                raise DocumentReadError(
                    f"{path.name} sheet {sheet_name!r} contains invalid XML: {exc}"
                ) from exc
            sheet_text = "\n".join(lines)
            units.append(
                DocUnit(
                    kind="sheet",
                    index=sheet_idx,
                    locator=sheet_name,
                    text=sheet_text,
                    normalized=normalize_passage_text(sheet_text),
                    row_numbers=tuple(row_nums),
                    truncated=truncated,
                )
            )
    return tuple(units), any_truncated


def _read_plain_text(path: Path) -> tuple[tuple[DocUnit, ...], bool]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    unit = DocUnit(
        kind="page",
        index=1,
        locator=1,
        text=text,
        normalized=normalize_passage_text(text),
    )
    return (unit,), False


def load_document(path: str | os.PathLike[str], *, rel_name: str | None = None) -> LoadedDocument:
    """Load one documentation file (``.pdf``, ``.xlsx``, ``.txt``, ``.md``, ``.rst``)."""
    p = Path(path)
    if not p.is_file():
        raise DocumentReadError(f"documentation file does not exist: {path}")
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_DOC_SUFFIXES:
        raise DocumentReadError(
            f"unsupported documentation file kind {suffix!r} for {p.name}; "
            f"supported kinds are {sorted(SUPPORTED_DOC_SUFFIXES)}"
        )
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if suffix == ".pdf":
        units, truncated = _read_pdf(p)
        kind = "pdf"
    elif suffix == ".xlsx":
        units, truncated = _read_xlsx(p)
        kind = "xlsx"
    else:
        units, truncated = _read_plain_text(p)
        kind = "text"
    return LoadedDocument(
        path=str(p.resolve()),
        name=p.name,
        rel_name=rel_name or p.name,
        kind=kind,
        sha256=digest,
        units=units,
        truncated=truncated,
    )


def load_documents(
    paths: Sequence[str | os.PathLike[str]],
    *,
    base_dir: str | os.PathLike[str] | None = None,
) -> DocumentCorpus:
    """Load a sequence of documentation files into a :class:`DocumentCorpus`."""
    base_resolved = Path(base_dir).resolve() if base_dir is not None else None
    resolved_paths = [Path(item) for item in paths]
    # S4: avoid leaking absolute host paths into rel_name when docs lie outside base_dir.
    raw_rels: list[str] = []
    ext_indices: list[int] = []
    for idx, p in enumerate(resolved_paths):
        rel_name: str | None = None
        if base_resolved is not None:
            try:
                rel_name = str(p.resolve().relative_to(base_resolved)).replace("\\", "/")
            except ValueError:
                rel_name = None
        if rel_name is None:
            rel_name = p.name
            ext_indices.append(idx)
        raw_rels.append(rel_name)
    # Disambiguate colliding external basenames using immediate parent folder name only.
    rel_counts: dict[str, int] = {}
    for rn in raw_rels:
        rel_counts[rn] = rel_counts.get(rn, 0) + 1
    for idx in ext_indices:
        if rel_counts.get(raw_rels[idx], 0) > 1:
            parent_name = resolved_paths[idx].resolve().parent.name
            if parent_name:
                raw_rels[idx] = f"{parent_name}/{resolved_paths[idx].name}"

    docs: list[LoadedDocument] = []
    for p, rel_name in zip(resolved_paths, raw_rels):
        docs.append(load_document(p, rel_name=rel_name))
    base_counts: dict[str, int] = {}
    for d in docs:
        base_counts[d.name] = base_counts.get(d.name, 0) + 1
    ambiguous = frozenset(name for name, count in base_counts.items() if count > 1)
    return DocumentCorpus(documents=tuple(docs), ambiguous_basenames=ambiguous)


def _parse_decimal(token: str) -> Decimal | None:
    cleaned = token.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        val = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not val.is_finite():
        return None
    return val


def _integer_word_in_passage(number: int, norm_passage: str) -> bool:
    """Match standalone English integer words while rejecting compounds (S1)."""
    words = _INT_TO_WORDS.get(number)
    if not words:
        return False
    units_alt = "|".join(_UNIT_WORDS)
    tens_alt = "|".join(_TENS_WORDS)
    for word in words:
        pattern = re.compile(
            r"(?<![a-z0-9_-])" + re.escape(word) + r"(?![a-z0-9_-])"
        )
        for match in pattern.finditer(norm_passage):
            before = norm_passage[: match.start()].rstrip()
            after = norm_passage[match.end() :].lstrip()
            # Reject unit words preceded by tens (e.g. "twenty eight")
            if word in _UNIT_WORDS and re.search(rf"(?:^|\s)(?:{tens_alt})$", before):
                continue
            # Reject any <=100 number word preceded by scale words (e.g. "one hundred twenty",
            # "two thousand five", "two thousand one hundred")
            if number < 100 and re.search(r"(?:^|\s)(?:hundred|thousand|million)(?:\s+and)?$", before):
                continue
            if number == 100 and re.search(r"(?:^|\s)(?:thousand|million)(?:\s+and)?$", before):
                continue
            # Reject any <100 number word acting as multiplier of hundred/thousand/million (e.g. "two hundred")
            if number < 100 and re.match(r"^(?:hundred|thousand|million)(?![a-z0-9_-])", after):
                continue
            # Reject tens words followed by unit words (e.g. "twenty eight")
            if word in _TENS_WORDS and re.match(rf"^(?:{units_alt})(?![a-z0-9_-])", after):
                continue
            # Reject bare "hundred" preceded by a multiplier > 1 (e.g. "two hundred" != 100)
            if word == "hundred" and re.search(
                rf"(?:^|\s)(?:{units_alt}|{tens_alt}|ten|eleven|twelve|"
                r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)$",
                before,
            ):
                continue
            # Reject "one hundred" / "hundred" followed by another number or scale word (e.g. "one hundred twenty", "one hundred thousand")
            if number == 100 and re.match(
                rf"^(?:and\s+)?(?:{tens_alt}|{units_alt}|ten|eleven|twelve|"
                r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
                r"thousand|million)(?![a-z0-9_-])",
                after,
            ):
                continue
            return True
    return False


def _token_in_normalized_passage(
    token: Any,
    norm_passage: str,
    *,
    allow_number_words: bool = False,
) -> bool:
    """Check whether *token* occurs in *norm_passage* with exact identifier/numeric bounds."""
    norm_tok = normalize_passage_text(token)
    if not norm_tok:
        return False
    # Numeric equivalence via Decimal (.5 == 0.5 == 0.50; 1000 == 1,000)
    req_dec = _parse_decimal(norm_tok)
    if req_dec is not None:
        for match in _NUMERIC_TOKEN_RE.finditer(norm_passage):
            cand = _parse_decimal(match.group(1))
            if cand is not None and cand == req_dec:
                return True
        if allow_number_words and req_dec == int(req_dec):
            return _integer_word_in_passage(int(req_dec), norm_passage)
        return False
    # Exact token match with identifier-safe boundaries where token edges are identifier chars
    left_bound = r"(?<![a-z0-9_])" if re.match(r"^[a-z0-9_]", norm_tok) else ""
    right_bound = r"(?![a-z0-9_])" if re.search(r"[a-z0-9_]$", norm_tok) else ""
    return re.search(left_bound + re.escape(norm_tok) + right_bound, norm_passage) is not None


def _page_has_formula_cue(raw_unit_text: str) -> bool:
    return _FORMULA_CUE_RE.search(raw_unit_text or "") is not None


def _fold_unit_wrapped_hyphens(norm_passage: str, raw_unit_text: str) -> str:
    """Fold only exact (left, right) hyphen pairs broken across a line wrap in *raw_unit_text*."""
    pre = unicodedata.normalize("NFKC", raw_unit_text or "").translate(_DASH_TRANSLATE)
    pairs = {
        (m.group(1).casefold(), m.group(2).casefold())
        for m in _WORD_WRAP_HYPHEN_RE.finditer(pre)
    }
    if not pairs:
        return norm_passage
    folded = norm_passage
    for left, right in sorted(pairs):
        pat = r"(?<![a-z0-9_])" + re.escape(left) + "-" + re.escape(right) + r"(?![a-z0-9_])"
        folded = re.sub(pat, left + right, folded)
    return folded


def verify_passage(
    corpus: DocumentCorpus,
    citation: Any,
    *,
    required_tokens: Sequence[Any] = (),
    required_any_tokens: Sequence[Any] = (),
    required_count_tokens: Sequence[Any] = (),
    formula_tokens: Sequence[Any] = (),
    formula_context_tokens: Sequence[Any] = (),
    allow_formula_tokens: bool = False,
) -> PassageCheckResult:
    """Verify one documentation citation against *corpus*.

    * ``required_tokens`` (variable names, method keywords, etc.) MUST appear
      verbatim in the cited passage and are NEVER exempted by formula fallback.
    * ``required_count_tokens`` (numeric counts such as replicate count or PV
      count) MUST appear in the cited passage (digits via Decimal equivalence
      or guarded English integer words) and are NEVER exempted by formula
      fallback (M2: closes the circular-count loophole).
    * ``formula_tokens`` (e.g., Fay's factor ``0.5``) normally must appear in
      the cited passage; ONLY when ``allow_formula_tokens=True`` AND
      ``citation["formula_rendered_non_text"] is True`` may they pass via the
      formula rule, which requires every ``formula_context_tokens`` to be
      present in the cited passage AND genuine math/extraction-failure cues on
      the cited page's raw text.
    """
    if not isinstance(citation, Mapping):
        return PassageCheckResult(ok=False, reason="citation must be a mapping")
    doc_name = citation.get("document")
    doc, err = corpus.resolve(str(doc_name or ""))
    if doc is None:
        return PassageCheckResult(ok=False, reason=err or "document not found")

    has_page = "page" in citation and citation.get("page") is not None
    has_sheet = "sheet" in citation and citation.get("sheet") is not None
    unit: DocUnit | None
    if doc.kind == "xlsx":
        if has_page:
            return PassageCheckResult(
                ok=False,
                reason=f"{doc.rel_name} is an .xlsx codebook; cite 'sheet', not 'page'",
                document=doc.rel_name,
            )
        if not has_sheet or not isinstance(citation.get("sheet"), str):
            return PassageCheckResult(
                ok=False,
                reason=f"{doc.rel_name} is an .xlsx codebook and requires a string 'sheet'",
                document=doc.rel_name,
            )
        sheet_name = citation["sheet"]
        unit = doc.get_sheet(sheet_name)
        if unit is None:
            return PassageCheckResult(
                ok=False,
                reason=f"sheet {sheet_name!r} does not exist in {doc.rel_name}",
                document=doc.rel_name,
                locator=sheet_name,
            )
    else:
        if has_sheet:
            return PassageCheckResult(
                ok=False,
                reason=f"{doc.rel_name} is a {doc.kind} document; cite 'page', not 'sheet'",
                document=doc.rel_name,
            )
        page_val = citation.get("page")
        if isinstance(page_val, bool) or not isinstance(page_val, int):
            return PassageCheckResult(
                ok=False,
                reason=f"citation 'page' for {doc.rel_name} must be a 1-based integer (got {page_val!r})",
                document=doc.rel_name,
            )
        unit = doc.get_page(page_val)
        if unit is None:
            return PassageCheckResult(
                ok=False,
                reason=f"page {page_val} is out of range for {doc.rel_name} (1..{doc.num_pages})",
                document=doc.rel_name,
                locator=page_val,
            )

    raw_passage = citation.get("passage")
    if not isinstance(raw_passage, str) or not raw_passage.strip():
        return PassageCheckResult(
            ok=False,
            reason="citation 'passage' must be a non-empty string",
            document=doc.rel_name,
            locator=unit.locator,
        )
    norm_passage = normalize_passage_text(raw_passage)
    if len(norm_passage) < MIN_PASSAGE_CHARS:
        return PassageCheckResult(
            ok=False,
            reason=(
                f"cited passage is too short ({len(norm_passage)} normalized chars; "
                f"minimum is {MIN_PASSAGE_CHARS})"
            ),
            document=doc.rel_name,
            locator=unit.locator,
        )
    if len(norm_passage) > MAX_PASSAGE_CHARS:
        return PassageCheckResult(
            ok=False,
            reason=(
                f"cited passage is too long ({len(norm_passage)} normalized chars; "
                f"maximum is {MAX_PASSAGE_CHARS})"
            ),
            document=doc.rel_name,
            locator=unit.locator,
        )
    used_folded = False
    folded_passage = norm_passage
    if norm_passage not in unit.normalized:
        folded_passage = _fold_unit_wrapped_hyphens(norm_passage, unit.text)
        if folded_passage != norm_passage and folded_passage in unit.normalized:
            used_folded = True
        else:
            return PassageCheckResult(
                ok=False,
                reason=(
                    f"cited passage was not found verbatim on {doc.rel_name} "
                    f"({unit.kind} {unit.locator!r})"
                ),
                document=doc.rel_name,
                locator=unit.locator,
            )

    def _has_non_count_token(tok: Any) -> bool:
        return _token_in_normalized_passage(tok, norm_passage, allow_number_words=False) or (
            used_folded
            and _token_in_normalized_passage(tok, folded_passage, allow_number_words=False)
        )

    # 1. Required non-formula tokens (variable names, method terms): never exempted.
    missing_req = [
        str(tok)
        for tok in required_tokens
        if not _has_non_count_token(tok)
    ]
    if missing_req:
        return PassageCheckResult(
            ok=False,
            reason=(
                f"cited passage on {doc.rel_name} ({unit.kind} {unit.locator!r}) "
                f"does not contain required token(s): {', '.join(missing_req)}"
            ),
            document=doc.rel_name,
            locator=unit.locator,
            missing_tokens=tuple(missing_req),
        )

    # 1b. Required concept/method cue (at least one token must appear verbatim; never exempted).
    any_candidates = [str(tok) for tok in required_any_tokens if str(tok or "").strip()]
    if any_candidates and not any(
        _has_non_count_token(tok)
        for tok in any_candidates
    ):
        return PassageCheckResult(
            ok=False,
            reason=(
                f"cited passage on {doc.rel_name} ({unit.kind} {unit.locator!r}) "
                f"does not mention any required concept cue ({', '.join(any_candidates[:6])})"
            ),
            document=doc.rel_name,
            locator=unit.locator,
            missing_tokens=tuple(any_candidates[:6]),
        )

    # 2. Required numeric count tokens: NEVER exempted by formula fallback (M2; strictly norm_passage).
    missing_counts = [
        str(tok)
        for tok in required_count_tokens
        if not _token_in_normalized_passage(tok, norm_passage, allow_number_words=True)
    ]
    if missing_counts:
        return PassageCheckResult(
            ok=False,
            reason=(
                f"cited passage on {doc.rel_name} ({unit.kind} {unit.locator!r}) "
                f"does not state claimed count(s): {', '.join(missing_counts)}"
            ),
            document=doc.rel_name,
            locator=unit.locator,
            missing_tokens=tuple(missing_counts),
        )

    # 3. Formula tokens (e.g., Fay factor): verbatim first, else guarded formula fallback.
    missing_formula = [
        str(tok)
        for tok in formula_tokens
        if not _has_non_count_token(tok)
    ]
    if not missing_formula:
        return PassageCheckResult(
            ok=True,
            document=doc.rel_name,
            locator=unit.locator,
            formula_fallback_used=False,
        )

    wants_fallback = citation.get("formula_rendered_non_text") is True
    if not (allow_formula_tokens and wants_fallback):
        return PassageCheckResult(
            ok=False,
            reason=(
                f"cited passage on {doc.rel_name} ({unit.kind} {unit.locator!r}) "
                f"does not contain claimed parameter(s): {', '.join(missing_formula)}"
            ),
            document=doc.rel_name,
            locator=unit.locator,
            missing_tokens=tuple(missing_formula),
        )

    if doc.kind == "xlsx":
        return PassageCheckResult(
            ok=False,
            reason="formula_rendered_non_text fallback does not apply to .xlsx codebooks",
            document=doc.rel_name,
            locator=unit.locator,
            missing_tokens=tuple(missing_formula),
        )

    if not formula_context_tokens:
        return PassageCheckResult(
            ok=False,
            reason="formula fallback requires at least one surrounding context token",
            document=doc.rel_name,
            locator=unit.locator,
            missing_tokens=tuple(missing_formula),
        )
    missing_ctx = [
        str(tok)
        for tok in formula_context_tokens
        if not _has_non_count_token(tok)
    ]
    if missing_ctx:
        return PassageCheckResult(
            ok=False,
            reason=(
                f"formula fallback passage on {doc.rel_name} page {unit.locator} "
                f"is missing surrounding method context: {', '.join(missing_ctx)}"
            ),
            document=doc.rel_name,
            locator=unit.locator,
            missing_tokens=tuple(missing_ctx),
        )
    if not _page_has_formula_cue(unit.text):
        return PassageCheckResult(
            ok=False,
            reason=(
                f"formula fallback claimed on {doc.rel_name} page {unit.locator}, "
                "but no math/formula extraction cues appear on that page"
            ),
            document=doc.rel_name,
            locator=unit.locator,
            missing_tokens=tuple(missing_formula),
        )
    return PassageCheckResult(
        ok=True,
        document=doc.rel_name,
        locator=unit.locator,
        formula_fallback_used=True,
    )


def search_docs(
    corpus: DocumentCorpus,
    query_terms: Sequence[str],
    *,
    max_passages: int = 12,
    window_chars: int = 1000,
) -> list[dict[str, Any]]:
    """Deterministic keyword retrieval returning contiguous verbatim excerpts (C2).

    Uses identifier-bounded term matches and centers each excerpt on the rarest
    matching query term in the corpus (so a huge codebook sheet lands directly
    on ``W_FSTUWT`` or ``ST292`` rather than an incidental substring early in
    the sheet).
    """
    terms = list(
        dict.fromkeys(
            normalize_passage_text(t) for t in query_terms if normalize_passage_text(t)
        )
    )
    if not terms or max_passages <= 0:
        return []

    term_patterns = [
        (
            term,
            re.compile(
                (r"(?<![a-z0-9_])" if re.match(r"^[a-z0-9_]", term) else "")
                + re.escape(term)
                + (r"(?![a-z0-9_])" if re.search(r"[a-z0-9_]$", term) else "")
            ),
            re.compile(
                (r"(?<![A-Za-z0-9_])" if re.match(r"^[a-z0-9_]", term) else "")
                + re.escape(term)
                + (r"(?![A-Za-z0-9_])" if re.search(r"[a-z0-9_]$", term) else ""),
                re.IGNORECASE,
            ),
        )
        for term in terms
    ]

    # Compute document-unit frequency for each term so rare/specific terms rank
    # higher and anchor the excerpt window.
    unit_freq: dict[str, int] = {term: 0 for term in terms}
    unit_hits: list[tuple[LoadedDocument, DocUnit, dict[str, int]]] = []
    for doc in corpus.documents:
        for unit in doc.units:
            if not unit.normalized:
                continue
            counts: dict[str, int] = {}
            for term, norm_pat, _raw_pat in term_patterns:
                cnt = len(norm_pat.findall(unit.normalized))
                if cnt > 0:
                    counts[term] = cnt
                    unit_freq[term] += 1
            if counts:
                unit_hits.append((doc, unit, counts))

    raw_pat_by_term = {term: raw_pat for term, _np, raw_pat in term_patterns}
    scored: list[tuple[int, float, int, str, int, LoadedDocument, DocUnit, int]] = []
    for doc, unit, counts in unit_hits:
        distinct_hits = len(counts)
        total_hits = sum(counts.values())
        rarity_score = sum(1.0 / max(1, unit_freq[t]) for t in counts)
        # Anchor excerpt on the rarest matching term (longest tie-break)
        anchor_term = min(counts.keys(), key=lambda t: (unit_freq[t], -len(t), t))
        m_raw = raw_pat_by_term[anchor_term].search(unit.text)
        hit_pos = m_raw.start() if m_raw is not None else 0
        scored.append(
            (
                -distinct_hits,
                -round(rarity_score, 6),
                -total_hits,
                doc.rel_name,
                unit.index,
                doc,
                unit,
                hit_pos,
            )
        )
    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
    results: list[dict[str, Any]] = []
    for _, _, _, _, _, doc, unit, hit_pos in scored[:max_passages]:
        raw = unit.text
        half = max(100, window_chars // 2)
        start = max(0, hit_pos - half)
        end = min(len(raw), start + window_chars)
        if end - start < window_chars and start > 0:
            start = max(0, end - window_chars)
        # Snap to whitespace boundaries without adding synthetic ellipses (C2)
        if start > 0:
            ws = raw.find(" ", start)
            if ws != -1 and ws < hit_pos:
                start = ws + 1
        if end < len(raw):
            ws = raw.rfind(" ", start, end)
            if ws != -1 and ws > hit_pos:
                end = ws
        excerpt = raw[start:end].strip()
        entry: dict[str, Any] = {
            "document": doc.rel_name,
            "excerpt": excerpt,
        }
        if unit.kind == "sheet":
            entry["sheet"] = unit.locator
        else:
            entry["page"] = unit.locator
        results.append(entry)
    return results
