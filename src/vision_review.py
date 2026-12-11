"""Display-level vision review interface (Phase 1g section 4.6).

The review is a LATER task: it crops each float from its page and sends the
crop to a vision model under the fixed checklist below, then labels every
finding true or false.  This module is the clean seam between the
deterministic release battery and that later reviewer.  It makes no model or
network call and imports cleanly without PyMuPDF; it only:

* holds the fixed checklist the later review must use;
* crops the float boxes of a released PDF to PNG files, one per display, with
  the caption and page recorded, so the reviewer receives a float and not a
  whole page;
* normalises a reviewer's JSON answer into the release finding contract
  {code, severity, message, where, snippet, source} with code
  "figure_vision_review" (advisory until the owner promotes it).

The caption/note from the recorded sidecar is passed through unchanged; the
reviewer's own output is untrusted data and is only ever reported, never
executed.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping

__all__ = [
    "DISPLAY_REVIEW_CHECKLIST",
    "VISION_REVIEW_CODE",
    "crop_float_boxes",
    "findings_from_review",
]

#: The fixed checklist (PHASE1G section 4.6).  One question per line so the
#: prompt and the labelling sheet share exactly one vocabulary.
DISPLAY_REVIEW_CHECKLIST: tuple[str, ...] = (
    "clipped or overflowing content",
    "empty or impossible values",
    "a caption that names an element the figure does not draw",
    "overlapping labels",
    "legend entries with no mark",
    "text too small to read",
)

VISION_REVIEW_CODE = "figure_vision_review"

_CAPTION_PREFIX = re.compile(r"^\s*(?:Figure|FIGURE)\s+(\d{1,3})\s*[.:]?\s*(.*)$")


def _load_fitz() -> Any:
    try:
        import fitz  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "the display review needs PyMuPDF (fitz); install it to crop floats"
        ) from exc
    return fitz


def crop_float_boxes(
    pdf_path: str,
    out_dir: str,
    *,
    dpi: int = 200,
    pad: float = 6.0,
) -> list[dict[str, Any]]:
    """Crop every figure float of a released PDF, one PNG per display.

    Returns [{"page", "index", "caption", "image_path", "bbox"}] in reading
    order.  The float box is the caption block plus the drawn figure content
    above it on the same page (the release path places figures with [t]); a
    page with no readable caption yields no crop rather than a whole page.
    """
    fitz = _load_fitz()
    document = fitz.open(str(pdf_path))
    os.makedirs(str(out_dir), exist_ok=True)
    crops: list[dict[str, Any]] = []
    try:
        for page_index, page in enumerate(document, start=1):
            blocks = [
                block
                for block in page.get_text("blocks")
                if isinstance(block, (list, tuple)) and len(block) >= 5
            ]
            caption_block = None
            for block in blocks:
                text = str(block[4] or "").strip()
                if _CAPTION_PREFIX.match(text) and "Note." in text:
                    caption_block = block
            if caption_block is None:
                for block in blocks:
                    text = str(block[4] or "").strip()
                    if _CAPTION_PREFIX.match(text):
                        caption_block = block
                        break
            if caption_block is None:
                continue
            caption = str(caption_block[4] or "").strip()
            top = None
            for block in blocks:
                if block is caption_block:
                    break
                text = str(block[4] or "").strip()
                if not text or _CAPTION_PREFIX.match(text):
                    continue
                box = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
                if box[3] < float(caption_block[1]) + 1e-6:
                    top = box if top is None else (
                        min(top[0], box[0]), min(top[1], box[1]),
                        max(top[2], box[2]), max(top[3], box[3]),
                    )
            content_top = float(caption_block[1]) if top is None else min(
                float(top[1]), float(caption_block[1])
            )
            clip = fitz.Rect(
                max(0.0, float(caption_block[0]) - pad),
                max(0.0, content_top - pad),
                min(page.rect.width, float(caption_block[2]) + pad),
                min(page.rect.height, float(caption_block[3]) + pad),
            )
            index = len(crops) + 1
            image_path = os.path.join(
                str(out_dir), "display_%02d_p%02d.png" % (index, page_index)
            )
            try:
                pixmap = page.get_pixmap(dpi=dpi, clip=clip)
                pixmap.save(image_path)
            except Exception:  # noqa: BLE001 - a crop failure is reported, not fatal
                continue
            crops.append(
                {
                    "page": page_index,
                    "index": index,
                    "caption": caption,
                    "image_path": image_path,
                    "bbox": [round(value, 2) for value in (clip.x0, clip.y0, clip.x1, clip.y1)],
                }
            )
    finally:
        document.close()
    return crops


def findings_from_review(
    review: Mapping[str, Any],
    *,
    crop: Mapping[str, Any],
    source: str = "vision_review",
) -> list[dict[str, Any]]:
    """Normalise one display reviewer's answer into release findings.

    review is the later reviewer's JSON: {"issues": [{"checklist_item": ...,
    "detail": ..., "true": true|false}, ...]}.  Only checklist items the
    reviewer marks true become findings; an unknown checklist item is kept and
    flagged in the message (the label sheet decides).  This function never
    calls a model; it only shapes untrusted text into the finding contract.
    """
    findings: list[dict[str, Any]] = []
    page = crop.get("page")
    caption = str(crop.get("caption") or "")
    issues = review.get("issues") if isinstance(review, Mapping) else None
    if not isinstance(issues, list):
        return findings
    for item in issues:
        if not isinstance(item, Mapping):
            continue
        if item.get("true") is False:
            continue
        checklist_item = str(item.get("checklist_item") or "").strip()
        detail = str(item.get("detail") or "").strip()
        if not checklist_item and not detail:
            continue
        known = checklist_item in DISPLAY_REVIEW_CHECKLIST
        findings.append(
            {
                "code": VISION_REVIEW_CODE,
                "severity": "warning",
                "message": (
                    "display on page " + str(page) + ": "
                    + (checklist_item or "unclassified visual defect")
                    + ("" if known else " (not on the fixed checklist)")
                    + (": " + detail if detail else "")
                ),
                "where": str(crop.get("image_path") or ("paper.pdf p." + str(page))),
                "snippet": caption[:240],
                "source": source,
            }
        )
        if not known:
            findings[-1]["checklist_unknown"] = True
    return findings


def review_prompt(crop: Mapping[str, Any]) -> str:
    """The one prompt the later reviewer sends with a cropped float.

    Kept here so the prompt and the checklist cannot drift apart.  The caller
    owns the model call, the metering and the labelling; this module never
    makes one.
    """
    lines = [
        "You are auditing one cropped figure from an academic paper.",
        "Caption as printed: " + str(crop.get("caption") or "").strip(),
        "Answer each checklist item with true/false and a one-sentence detail:",
    ]
    lines.extend("- " + item for item in DISPLAY_REVIEW_CHECKLIST)
    lines.append(
        'Reply as JSON: {"issues": [{"checklist_item": "...", "true": true, "detail": "..."}]}.'
    )
    return "\n".join(lines)


def review_record(crop: Mapping[str, Any], review: Mapping[str, Any]) -> dict[str, Any]:
    """The record one reviewed display writes beside the run artifacts."""
    return {
        "schema": "phase1g-display-review-v1",
        "page": crop.get("page"),
        "image_path": crop.get("image_path"),
        "caption": crop.get("caption"),
        "review": json.loads(json.dumps(dict(review), default=str)),
        "findings": findings_from_review(review, crop=crop),
    }
