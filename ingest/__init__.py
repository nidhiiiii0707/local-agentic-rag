"""Ingestion: file bytes -> elements -> chunks.

Every parser returns the same element format, so the rest of the app
never needs to know which file type something came from:

    {"type": "text" | "table",
     "text": str,                       # tables are Markdown
     "metadata": {"source": str, "page": int | None}}

Table elements also carry:
     "rows": list[list[str]]            # first row is the (cleaned) header
     "label": str | None                # caption like "Table 1: ...", if found

To support a new file type, write a parser and add it to PARSERS.
"""
from pathlib import Path

from .chunker import chunk_elements, chunk_text
from .pdf_parser import parse_pdf
from .txt_parser import parse_txt

PARSERS = {".pdf": parse_pdf, ".txt": parse_txt}
SUPPORTED_TYPES = [ext.lstrip(".") for ext in PARSERS]  # for the upload widget


def parse_file(filename: str, data: bytes) -> list[dict]:
    ext = Path(filename).suffix.lower()
    if ext not in PARSERS:
        raise ValueError(f"Unsupported file type: {ext or 'none'}")
    return PARSERS[ext](filename, data)
