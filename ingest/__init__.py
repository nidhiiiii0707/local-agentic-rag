"""Ingestion: file bytes -> elements -> chunks.

Every parser returns (elements, pages) in the same format, so the rest of
the app never needs to know which file type something came from:

    element = {"type": "text" | "table",
               "text": str,                       # tables are Markdown
               "metadata": {"source": str, "page": int | None, "ocr": True (OCR'd pages only)}}

Table elements also carry:
               "rows": list[list[str]]            # first row is the (cleaned) header
               "label": str | None                # caption like "Table 1: ...", if found

    pages = one {"page", "method": "text" | "ocr" | "failed", ...} per PDF page
            ([] for file types without pages)

To support a new file type, write a parser and add it to PARSERS.
"""
from pathlib import Path

from config import OCR_WARN_CONFIDENCE
from .chunker import chunk_elements, chunk_text
from .pdf_parser import parse_pdf
from .txt_parser import parse_txt

PARSERS = {".pdf": parse_pdf, ".txt": parse_txt}
SUPPORTED_TYPES = [ext.lstrip(".") for ext in PARSERS]  # for the upload widget


def parse_file(filename: str, data: bytes) -> tuple[list[dict], list[dict]]:
    ext = Path(filename).suffix.lower()
    if ext not in PARSERS:
        raise ValueError(f"Unsupported file type: {ext or 'none'}")
    return PARSERS[ext](filename, data)


def page_report(pages: list[dict]) -> tuple[str, list[str]]:
    """Summarise per-page extraction, e.g. ("12 pages: 10 text, 2 OCR, 0 failed", [warnings])."""
    if not pages:
        return "", []
    count = {m: sum(p["method"] == m for p in pages) for m in ("text", "ocr", "failed")}
    summary = (f"{len(pages)} page{'s' * (len(pages) != 1)}: {count['text']} text, "
               f"{count['ocr']} OCR, {count['failed']} failed")
    warnings = []
    low = [p for p in pages if p["method"] == "ocr" and p["low"]]
    if low:
        warnings.append(f"Low OCR confidence (below {OCR_WARN_CONFIDENCE:.0%}) on {_pages(low, True)}: "
                        "answers from there may contain misread words or numbers.")
    failed = [p for p in pages if p["method"] == "failed"]
    if failed:
        warnings.append(f"Skipped {_pages(failed)}: unreadable even with OCR, so nothing "
                        "from there was indexed.")
    return summary, warnings


def _pages(pages: list[dict], with_confidence: bool = False) -> str:
    """'page 3' or 'pages 3 (61%), 7 (55%)'."""
    items = [f"{p['page']} ({p['confidence']:.0%})" if with_confidence else str(p["page"]) for p in pages]
    return f"page{'s' * (len(items) > 1)} {', '.join(items)}"
