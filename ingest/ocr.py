"""OCR for PDF pages that have no usable text layer (scans, photos of pages).

RapidOCR runs on the CPU through onnxruntime, so it never takes GPU memory
away from Ollama. It is only loaded the first time a page actually needs it.
"""
import re

import numpy as np

from config import OCR_DPI, OCR_MIN_CONFIDENCE, OCR_WARN_CONFIDENCE

MIN_TEXT_CHARS = 20  # fewer real characters than this = "no usable text"
MAX_GARBLED = 0.3    # more than 30% junk characters = broken text layer

# Junk a broken text layer produces: "(cid:123)" glyph codes from fonts with
# no character map, the U+FFFD replacement character, and control characters.
JUNK = re.compile(r"\(cid:\d+\)|�|[\x00-\x08\x0b\x0c\x0e-\x1f]")

_engine = None


def needs_ocr(text: str) -> str | None:
    """Return why this page's own text is unusable ("empty"/"garbled"), or None if it is fine."""
    stripped = "".join(text.split())
    junk = sum(len(m) for m in JUNK.findall(stripped))
    if len(stripped) - junk < MIN_TEXT_CHARS:
        return "empty"
    if junk / len(stripped) > MAX_GARBLED:
        return "garbled"
    return None


def ocr_page(page) -> dict:
    """OCR one pdfplumber page. Returns {text, confidence, status}.

    status is "ok", "low" (indexed, but the user is warned) or "failed"
    (not indexed: storing garbage would only produce wrong answers later).
    """
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR  # slow import; only when needed
        # text_score=0: return EVERY detected line, even unreadable ones, so
        # they count against the page's confidence instead of vanishing.
        # (The default 0.5 drops them silently: a page could lose lines and
        # still report 98% confidence.)
        _engine = RapidOCR(text_score=0.0)

    image = np.array(page.to_image(resolution=OCR_DPI).original.convert("RGB"))
    # use_cls=False: the angle classifier flipped upright lines on our test
    # scan, which then read as blanks. Without it, upside-down pages can't
    # be read (they come out as low confidence or failed), but OCR is ~2x faster.
    boxes, _ = _engine(image, use_cls=False)
    if not boxes:
        return {"text": "", "confidence": 0.0, "status": "failed"}

    # Page confidence = average line score, weighted by each line's WIDTH on
    # the page. Width, not text length: a line that failed to read has almost
    # no text, so text length would hide exactly the failures we want to see.
    widths = [max(p[0] for p in pts) - min(p[0] for p in pts) for pts, _, _ in boxes]
    confidence = sum(float(s) * w for (_, _, s), w in zip(boxes, widths)) / max(sum(widths), 1)
    status = ("failed" if confidence < OCR_MIN_CONFIDENCE
              else "low" if confidence < OCR_WARN_CONFIDENCE else "ok")
    # Unreadable lines still count above, but aren't indexed: garbage text
    # only gives the search something wrong to match.
    readable = [b for b in boxes if float(b[2]) >= OCR_MIN_CONFIDENCE and b[1].strip()]
    text = to_lines(readable) if status != "failed" else ""
    return {"text": text, "confidence": confidence, "status": status}


def to_lines(boxes: list) -> str:
    """Rebuild reading order: group detected text boxes into lines by height on the page.

    RapidOCR returns one box per run of text, e.g. each table cell separately.
    Boxes whose vertical centres are within half a line height of each other
    belong to the same line; within a line they are read left to right.
    """
    items = []
    for points, text, _ in boxes:
        ys = [p[1] for p in points]
        items.append({"x": min(p[0] for p in points), "y": (min(ys) + max(ys)) / 2,
                      "h": max(ys) - min(ys), "text": text})

    lines: list[list[dict]] = []
    for item in sorted(items, key=lambda i: i["y"]):
        if lines and abs(item["y"] - lines[-1][0]["y"]) < lines[-1][0]["h"] / 2:
            lines[-1].append(item)
        else:
            lines.append([item])
    return "\n".join(" ".join(i["text"] for i in sorted(line, key=lambda i: i["x"]))
                     for line in lines)
