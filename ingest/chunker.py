"""Turn elements into chunks: {"text": str, "metadata": {source, page, type}}.

Chunk types: "text", "table" (whole table or a row-split piece of it) and
"table_row" (one data row written as "Column: value; ...").
"""
import json

from config import CHUNK_OVERLAP, CHUNK_SIZE, TABLE_MAX_CHARS

from .tables import row_sentence


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into pieces of about `size` characters.

    Each chunk starts `overlap` characters before the previous one ended,
    so a sentence cut at a boundary still appears whole in one of them.
    """
    text = " ".join(text.split())  # collapse newlines and repeated spaces
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        # Move the cut back to the last space so we don't split a word.
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start:
                end = space
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        # Step back by `overlap`, but always move forward at least one char.
        next_start = max(end - overlap, start + 1)
        # That point may land mid-word, so move forward to the next space.
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return chunks


def split_table(markdown: str, max_chars: int = TABLE_MAX_CHARS) -> list[str]:
    """Keep a table whole if it fits; otherwise split by rows.

    Every piece repeats the header (and the --- line under it), so each
    piece still says which column is which on its own.
    """
    if len(markdown) <= max_chars:
        return [markdown]
    lines = markdown.split("\n")
    header, rows = lines[:2], lines[2:]
    pieces, current = [], []
    for row in rows:
        if current and len("\n".join(header + current + [row])) > max_chars:
            pieces.append("\n".join(header + current))
            current = []
        current.append(row)  # a single huge row still gets its own piece
    pieces.append("\n".join(header + current))
    return pieces


def table_title(el: dict) -> str:
    """e.g. 'Table 1: Light stations (page 1)', or 'Table on page 1' without a caption."""
    page = el["metadata"].get("page")
    if el.get("label"):
        return f"{el['label']} (page {page})" if page else el["label"]
    return f"Table on page {page}" if page else "Table"


def chunk_elements(elements: list[dict]) -> list[dict]:
    chunks = []
    table_count = 0

    def add(text: str, el: dict, chunk_type: str, **extra) -> None:
        chunks.append({"text": text, "metadata": {**el["metadata"], "type": chunk_type, **extra}})

    for el in elements:
        if el["type"] != "table":
            for piece in chunk_text(el["text"]):
                add(piece, el, "text")
            continue

        # The same id goes on the table and on its rows, so a retrieved row
        # can fetch its own table (parent retrieval), even if a page has two.
        table_count += 1
        table_id = f"t{table_count}"
        title = table_title(el)
        # Whole table: good for questions across rows ("which is tallest?").
        # Never chunk_text here: it would erase the line breaks Markdown needs.
        for piece in split_table(el["text"]):
            add(f"{title}\n\n{piece}", el, "table", table_id=table_id, table_label=title)
        # One chunk per row: about one thing only, so it scores high in search
        # for questions about a single cell ("height of Hollin Sound?").
        # row_json keeps the cells as data, so table_query can compute over
        # them without parsing text back apart.
        header, *body = el.get("rows") or [[]]
        for row in body:
            sentence = row_sentence(header, row)
            if sentence:
                add(f"{title}. {sentence}", el, "table_row", table_id=table_id, table_label=title,
                    row_json=json.dumps(dict(zip(header, row)), ensure_ascii=False))
    return chunks
