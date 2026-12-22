"""PDF: per page, one text element plus one element per table.

pdfplumber finds tables by their ruling lines (the drawn cell borders).
Tables without borders are not detected; their content stays in the text.

Pages with no usable text layer (scans) are OCR'd instead. OCR gives plain
lines of text, so a table on a scanned page becomes text, not a table.
"""
import io
import re

import pdfplumber

from .ocr import needs_ocr, ocr_page
from .tables import normalize_table, to_markdown

# A caption line such as "Table 2: Annual costs" or "TABLE 3 - ...".
CAPTION = re.compile(r"^(table|tab\.)\s*[\dIVX]", re.IGNORECASE)


def parse_pdf(filename: str, data: bytes) -> tuple[list[dict], list[dict]]:
    """Return (elements, pages). pages has one entry per page:
    {"page", "method": "text"|"ocr"|"failed", "confidence", "reason"}."""
    elements, pages = [], []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            meta = {"source": filename, "page": page_number}

            reason = needs_ocr(page.extract_text() or "")
            if reason:
                result = ocr_page(page)
                info = {"page": page_number, "confidence": round(result["confidence"], 3),
                        "reason": reason, "low": result["status"] == "low"}
                if result["status"] == "failed":
                    pages.append({**info, "method": "failed"})  # skipped, not indexed
                    continue
                pages.append({**info, "method": "ocr"})
                elements.append({"type": "text", "text": result["text"],
                                 "metadata": {**meta, "ocr": True}})
                continue
            pages.append({"page": page_number, "method": "text"})

            tables = []  # (bounding box, rows) for each real table on the page
            for table in page.find_tables():
                rows = clean_rows(table.extract())
                # A box drawn around a single line or cell is not a real table.
                if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                    tables.append((table.bbox, normalize_table(rows)))

            # Take the page text from OUTSIDE the tables. Otherwise each table
            # would be stored twice: once as Markdown, once as jumbled text.
            boxes = [bbox for bbox, _ in tables]
            text = page.filter(lambda obj: not inside_any(obj, boxes)).extract_text() or ""

            if text.strip():  # a page that is only a table has no text outside it
                elements.append({"type": "text", "text": text, "metadata": dict(meta)})
            for bbox, rows in tables:
                elements.append({
                    "type": "table",
                    "text": to_markdown(rows),
                    "rows": rows,                       # used for row chunks
                    "label": find_caption(page, bbox),  # None if there is no caption
                    "metadata": dict(meta),
                })
    return elements, pages


def find_caption(page, bbox) -> str | None:
    """Return a 'Table N: ...' line from just above the table, if there is one."""
    top = bbox[1]
    if top < 1:
        return None
    above = page.crop((0, max(0, top - 40), page.width, top)).extract_text() or ""
    lines = [line.strip() for line in above.splitlines() if line.strip()]
    return lines[-1] if lines and CAPTION.match(lines[-1]) else None


def inside_any(obj: dict, boxes: list[tuple]) -> bool:
    """True if the centre of a PDF object (a character, line...) lies in any box."""
    cx = (obj["x0"] + obj["x1"]) / 2
    cy = (obj["top"] + obj["bottom"]) / 2
    return any(x0 <= cx <= x1 and top <= cy <= bottom for x0, top, x1, bottom in boxes)


def clean_rows(raw: list[list]) -> list[list[str]]:
    rows = []
    for row in raw:
        # Empty or merged cells come back as None; cells that wrap onto
        # several lines contain newlines. Normalise both.
        cells = [" ".join((cell or "").split()) for cell in row]
        if any(cells):  # drop rows that are completely empty
            rows.append(cells)
    return rows
