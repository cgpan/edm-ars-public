r"""Deterministic checks on what the compiled PDF actually says.

Phase 1b made an unknown number key a LaTeX error, which was necessary and
not sufficient: the paper the owner read had 113 raw key strings in its PDF
and still counted as "0 LaTeX errors", because

* the guarded include  \IfFileExists{numbers.tex}{\input{numbers}}{}  had
  been rewritten by the jargon pass to  \IfFileExists{the reported
  statistics}{...}, so numbers.tex never loaded;
* \val was therefore undefined, and pdflatex's response to an undefined
  control sequence is to print its argument as text -- the key appears in
  the PDF *and* the log gets an error the repair loop could count, but the
  PDF exists and the paper shipped;
* an unresolved \ref is only a warning, so "Table ??" also passed.

This module reads the artifact the reader reads -- the PDF text -- and the
compiler's unresolved-reference warnings. It is deliberately independent of
LaTeX exit codes. A build can only be called clean when the PDF carries no
key-like string, no "??", no "Unknown number key", and the log carries no
undefined reference or citation.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

#: Artifact roots every run may report. A key-like string with one of these
#: prefixes is a raw key, whether or not this run defined it: the reader is
#: seeing an internal identifier, which is the defect either way.
DEFAULT_KEY_PREFIXES: tuple[str, ...] = (
    "results",
    "data_report",
    "research_spec",
)

_KEY_CHARS = r"[A-Za-z0-9_.\-]"

#: "Reference 'tab:x' on page 3 undefined" / "Citation 'foo' on page 1 undefined"
_UNDEFINED_RE = re.compile(
    r"(?P<kind>Reference|Citation)\s+[\x60'\"](?P<key>[^\x60'\"]+)[\x60'\"]\s+"
    r"on\s+page\s+\d+\s+undefined",
    re.IGNORECASE,
)
#: Composite wording: "There were undefined references."
_UNDEFINED_SUMMARY_RE = re.compile(r"There were undefined references", re.IGNORECASE)


@dataclass
class PdfIntegrity:
    """What the PDF text and the compiler log say about this build."""

    pdf_found: bool = False
    pdf_pages: int = 0
    text_chars: int = 0
    raw_keys: list[str] = field(default_factory=list)
    raw_key_occurrences: int = 0
    placeholder_refs: int = 0
    unknown_number_key: list[str] = field(default_factory=list)
    undefined_references: list[str] = field(default_factory=list)
    undefined_citations: list[str] = field(default_factory=list)
    undefined_reference_summary: bool = False
    text_extraction_error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return (
            self.pdf_found
            and not self.raw_keys
            and self.placeholder_refs == 0
            and not self.unknown_number_key
            and not self.undefined_references
            and not self.undefined_citations
            and not self.undefined_reference_summary
            and not self.text_extraction_error
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "pdf_found": self.pdf_found,
            "pdf_pages": self.pdf_pages,
            "text_chars": self.text_chars,
            "raw_key_occurrences": self.raw_key_occurrences,
            "raw_keys": self.raw_keys[:50],
            "n_distinct_raw_keys": len(self.raw_keys),
            "placeholder_refs": self.placeholder_refs,
            "unknown_number_key": self.unknown_number_key[:10],
            "undefined_references": self.undefined_references[:20],
            "undefined_citations": self.undefined_citations[:20],
            "undefined_reference_summary": self.undefined_reference_summary,
            "text_extraction_error": self.text_extraction_error,
        }


def key_prefixes(keys: Iterable[str] = ()) -> tuple[str, ...]:
    """Default artifact roots plus the first segment of every known key."""
    found = set(DEFAULT_KEY_PREFIXES)
    for key in keys:
        head = str(key).split(".", 1)[0].strip()
        if head and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", head):
            found.add(head)
    return tuple(sorted(found, key=len, reverse=True))


def _key_pattern(prefixes: Iterable[str]) -> re.Pattern[str]:
    roots = "|".join(re.escape(p) for p in prefixes) or "results"
    # A boundary before the root, then the dotted path. Trailing dots and
    # hyphens are stripped after the match: a sentence-ending period is not
    # part of the identifier.
    return re.compile(r"(?<![A-Za-z0-9_.])(?:" + roots + r")\." + _KEY_CHARS + "+")


def scan_text(
    text: str,
    *,
    log_text: str = "",
    prefixes: Iterable[str] = DEFAULT_KEY_PREFIXES,
) -> PdfIntegrity:
    """Scan extracted PDF text and a pdflatex log. Pure; no file I/O."""
    result = PdfIntegrity(pdf_found=bool(text is not None), text_chars=len(text or ""))
    matches = [m.group(0).rstrip(".-") for m in _key_pattern(prefixes).finditer(text or "")]
    result.raw_key_occurrences = len(matches)
    # Stable, distinct, in first-appearance order.
    seen: set[str] = set()
    for key in matches:
        if key not in seen:
            seen.add(key)
            result.raw_keys.append(key)
    result.placeholder_refs = len(re.findall(r"\?\?", text or ""))
    result.unknown_number_key = re.findall(
        r"Unknown number key:\s*([^\s}]+)", text or ""
    )
    for match in _UNDEFINED_RE.finditer(log_text or ""):
        key = match.group("key").strip()
        if match.group("kind").lower() == "reference":
            result.undefined_references.append(key)
        else:
            result.undefined_citations.append(key)
    result.undefined_references = sorted(set(result.undefined_references))
    result.undefined_citations = sorted(set(result.undefined_citations))
    result.undefined_reference_summary = bool(
        _UNDEFINED_SUMMARY_RE.search(log_text or "")
    )
    return result


def _extract_with_pypdf(path: Path) -> tuple[str, int]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - one bad page must not hide the rest
            pages.append("")
    return "\n".join(pages), len(reader.pages)


def _extract_with_pdftotext(path: Path) -> tuple[str, int]:
    proc = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pdftotext failed: {proc.stderr[:200]}")
    pages = proc.stdout.count("\f")
    return proc.stdout, max(pages, 1)


def extract_pdf_pages(path: str | Path) -> list[str]:
    """Per-page PDF text, in page order (page 1 first).

    Phase 1d prose checks must report the page number the owner reads, so the
    check has to see page boundaries rather than one concatenated blob.  The
    preferred extractor is the same pdftotext -layout the owner used (form
    feeds mark page boundaries); pypdf is the fallback.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    if shutil.which("pdftotext"):
        try:
            proc = subprocess.run(
                ["pdftotext", "-layout", str(p), "-"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=120,
            )
            if proc.returncode == 0:
                pages = proc.stdout.split("\f")
                if pages and not pages[-1].strip():
                    pages = pages[:-1]
                if pages:
                    return pages
        except Exception:  # noqa: BLE001 - fall back to pypdf
            pass
    pages = []
    from pypdf import PdfReader

    reader = PdfReader(str(p))
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - one bad page must not hide the rest
            pages.append("")
    return pages


def extract_pdf_text(path: str | Path) -> tuple[str, int]:
    """Extract text with pypdf, falling back to pdftotext.

    pypdf is a Python dependency and exists in the test environment. The
    command-line tool is preferred when present because it is the same
    extraction the owner used when reading the paper, so the guard measures
    the artifact the reader saw, not a different rendering.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    if shutil.which("pdftotext"):
        try:
            return _extract_with_pdftotext(p)
        except Exception:
            pass
    return _extract_with_pypdf(p)


# ---------------------------------------------------------------------------
# Phase 1e §3.5: PDF-level figure facts (produced once, mapped in release.py)
# ---------------------------------------------------------------------------
#
# The displays track owns src/figure_checks.py (run_figure_checks).  This
# module PREFERS that module via a guarded import and only falls back to the
# minimal reader-visible checks below when it has not landed or cannot read
# the PDF.  One producer runs per pipeline: finalize maps the codes to the
# release facts, so figure_not_rendered / required_display_missing are never
# produced twice.

#: Codes the fallback producer can report.  figure_metadata_missing is
#: produced by src.manuscript_checks.check_figure_metadata (sidecar fields),
#: not here, so a run cannot count the same figure twice.
FIGURE_PDF_FACT_CODES: tuple[str, ...] = (
    "figure_not_rendered",
    "figure_metadata_missing",
    "required_display_missing",
)

#: Page geometry tolerance: the text block is the page deflated by the
#: template's margins.  54 pt (0.75 in) is deliberately generous: a figure
#: that overflows by more than that is off the page to a reader, which is the
#: owner's G9 defect (image from y=75 pt to y=894 pt on a 792 pt page).
FIGURE_MARGIN_PT = 54.0
#: A raster smaller than this is decoration (a logo, a rule), not a display.
MIN_FIGURE_PT = 72.0


def _fallback_display_plan(spec: Optional[dict[str, Any]], run_dir: Path) -> list[str]:
    """Required display ids, from the displays track or the spec itself.

    §3.1: "The locked spec lists the required displays."  When
    src.figure_contract.display_plan exists it is authoritative; otherwise the
    spec's own required_displays field is read, and an absent field means no
    required display can be named -- a required-display fact is then not
    produced (absence of a plan is not evidence a display is missing).
    """
    results_payload: dict[str, Any] = {}
    try:
        results_payload = json.loads(
            (run_dir / "results.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        results_payload = {}
    try:
        from src.figure_contract import display_plan  # type: ignore
    except Exception:  # noqa: BLE001 - displays track not present yet
        display_plan = None  # type: ignore[assignment]
    if display_plan is not None:
        try:
            plan = display_plan(spec or {}, results_payload)
        except Exception:  # noqa: BLE001 - a plan error is not a display fact
            plan = None
        if isinstance(plan, dict):
            required = plan.get("required") or plan.get("required_displays") or []
            return [str(item) for item in required]
    if isinstance(spec, dict):
        declared = spec.get("required_displays") or spec.get("displays")
        if isinstance(declared, list):
            return [
                str(item.get("id") if isinstance(item, dict) else item)
                for item in declared
            ]
    return []


def _present_display_ids(run_dir: Path, pdf_text: str) -> set[str]:
    """Display ids the run's artifacts and PDF show as present."""
    present: set[str] = set()
    for path in sorted(run_dir.glob("fig_*.json")):
        stem = path.stem
        present.add(stem[len("fig_"):] if stem.startswith("fig_") else stem)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("id"):
            present.add(str(payload["id"]))
    for match in re.finditer(r"Figure\s+(\d+)", pdf_text):
        present.add(match.group(1))
    return present


def _fallback_figure_findings(
    pdf_path: Path,
    run_dir: Path,
    spec: Optional[dict[str, Any]],
    include_required_displays: bool = True,
) -> list[dict[str, Any]]:
    """The reader-visible fallback: caption same page, image inside text block."""
    findings: list[dict[str, Any]] = []
    try:
        import pymupdf  # type: ignore
    except ImportError:  # pragma: no cover - pymupdf is a host dependency
        try:
            import fitz as pymupdf  # type: ignore
        except ImportError:
            return findings
    try:
        document = pymupdf.open(str(pdf_path))
    except Exception as exc:  # noqa: BLE001 - unreadable PDF is a check error
        raise RuntimeError("pymupdf could not open the PDF: " + str(exc)) from exc
    page_texts: list[str] = []
    try:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text() or ""
            page_texts.append(text)
            try:
                images = page.get_images(full=True)
            except Exception:  # noqa: BLE001 - a broken page is skipped
                images = []
            rect = page.rect
            for image in images:
                try:
                    bbox = page.get_image_bbox(image)
                except Exception:  # noqa: BLE001 - image without a placement
                    bbox = None
                if bbox is not None:
                    if bbox.width < MIN_FIGURE_PT or bbox.height < MIN_FIGURE_PT:
                        continue
                    outside = (
                        bbox.x0 < FIGURE_MARGIN_PT - 1
                        or bbox.y0 < FIGURE_MARGIN_PT - 1
                        or bbox.x1 > rect.width - FIGURE_MARGIN_PT + 1
                        or bbox.y1 > rect.height - FIGURE_MARGIN_PT + 1
                    )
                    if outside:
                        findings.append(
                            {
                                "code": "figure_not_rendered",
                                "severity": "error",
                                "detail": (
                                    "an image on page "
                                    + str(page_number)
                                    + " leaves the text block (bbox "
                                    + ", ".join(
                                        f"{value:.0f}"
                                        for value in (bbox.x0, bbox.y0, bbox.x1, bbox.y1)
                                    )
                                    + " on a "
                                    + f"{rect.width:.0f}x{rect.height:.0f}"
                                    + " pt page); the reader sees a cropped figure"
                                ),
                                "page": page_number,
                                "fail_closed": True,
                                "source": "pdf_integrity.fallback",
                            }
                        )
                caption_here = bool(re.search(r"Figure\s+\d+", text))
                if not caption_here:
                    findings.append(
                        {
                            "code": "figure_not_rendered",
                            "severity": "error",
                            "detail": (
                                "page "
                                + str(page_number)
                                + " carries a figure image but no figure caption: "
                                "the caption is missing from the figure's page"
                            ),
                            "page": page_number,
                            "fail_closed": True,
                            "source": "pdf_integrity.fallback",
                        }
                    )
        required = _fallback_display_plan(spec, run_dir) if include_required_displays else []
        if required:
            present = _present_display_ids(run_dir, "\n".join(page_texts))
            for identifier in required:
                if str(identifier) in present:
                    continue
                findings.append(
                    {
                        "code": "required_display_missing",
                        "severity": "error",
                        "detail": (
                            "required display " + repr(str(identifier))
                            + " is absent from the main text (§3.1)"
                        ),
                        "page": None,
                        "fail_closed": True,
                        "source": "pdf_integrity.fallback",
                    }
                )
    finally:
        document.close()
    return findings


def run_pdf_figure_checks(
    run_dir: str | Path,
    *,
    spec: Optional[dict[str, Any]] = None,
    pdf_path: str | Path | None = None,
    include_required_displays: bool = True,
) -> dict[str, Any]:
    """Run the display checks and return JSON-ready findings.

    Returns {"findings": [...], "source": "figure_checks"|"pdf_integrity",
    "unavailable": str|None}.  The displays track's src.figure_checks is
    preferred when importable (the interface doc names it the producer of the
    PDF-level figure facts); this module's fallback runs only when it is
    absent or fails.  finalize de-duplicates the metadata code against the
    sidecar-level producer so one defect is counted once.
    """
    run_dir = Path(run_dir)
    target = Path(pdf_path) if pdf_path else run_dir / "paper.pdf"
    if not target.exists():
        return {
            "findings": [],
            "source": "none",
            "unavailable": "paper.pdf not found",
        }
    findings: list[dict[str, Any]] = []
    source = "pdf_integrity"
    try:
        from src.figure_checks import run_figure_checks as _displays_checks  # type: ignore
    except Exception:  # noqa: BLE001 - the displays track has not landed yet
        _displays_checks = None
    if _displays_checks is not None:
        raw: Any = None
        try:
            raw = _displays_checks(run_dir, spec=spec, pdf_path=target)
        except TypeError:
            try:
                raw = _displays_checks(str(run_dir))
            except Exception:  # noqa: BLE001 - fall back to the minimal check
                raw = None
        except Exception:  # noqa: BLE001 - fall back to the minimal check
            raw = None
        if isinstance(raw, list):
            source = "figure_checks"
            for item in raw:
                if not isinstance(item, dict):
                    continue
                code = str(item.get("code") or "")
                if code not in FIGURE_PDF_FACT_CODES:
                    continue
                findings.append(
                    {
                        "code": code,
                        "severity": str(item.get("severity") or "error"),
                        "detail": str(item.get("detail") or item.get("message") or ""),
                        "page": item.get("page"),
                        "fail_closed": bool(item.get("fail_closed", True)),
                        "source": "figure_checks",
                    }
                )
    if not findings:
        try:
            findings = _fallback_figure_findings(
                target, run_dir, spec, include_required_displays
            )
        except Exception as exc:  # noqa: BLE001 - the caller records a check error
            return {
                "findings": [],
                "source": source,
                "unavailable": "run_pdf_figure_checks: " + type(exc).__name__ + ": " + str(exc),
            }
    return {"findings": findings, "source": source, "unavailable": None}


def check_pdf(
    pdf_path: str | Path,
    *,
    log_path: str | Path | None = None,
    prefixes: Iterable[str] = DEFAULT_KEY_PREFIXES,
) -> PdfIntegrity:
    """Read the compiled PDF and its log, and report every integrity defect."""
    p = Path(pdf_path)
    if not p.exists():
        return PdfIntegrity(pdf_found=False, text_extraction_error="paper.pdf not found")
    try:
        text, pages = extract_pdf_text(p)
    except Exception as exc:  # noqa: BLE001 - an unreadable PDF is a finding
        return PdfIntegrity(
            pdf_found=True,
            text_extraction_error=f"{type(exc).__name__}: {exc}",
        )
    log_text = ""
    if log_path is not None and Path(log_path).exists():
        try:
            log_text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            log_text = ""
    result = scan_text(text, log_text=log_text, prefixes=prefixes)
    result.pdf_found = True
    result.pdf_pages = pages
    return result
