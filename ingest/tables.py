"""Table helpers shared by any parser that finds tables.

A table is a list of rows (lists of cell strings); the first row is the header.
"""
import re

# A cell that is empty or only a number, e.g. "", "26", "1,250", "-3.5%".
NUMBER_LIKE = re.compile(r"^[\d.,%$€£+\-\s]*$")


def normalize_table(rows: list[list[str]]) -> list[list[str]]:
    """Return rows whose first row is a clean, usable header.

    - Rows of different lengths are padded with "" to the same width.
    - If the first row looks like data (every cell empty or a number),
      the table has no header: generic names "Col 1", "Col 2"... are added.
    - Empty header cells become "Col N"; repeated names get " (2)", " (3)".
    """
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    if all(NUMBER_LIKE.match(cell) for cell in rows[0]):
        header, body = [""] * width, rows  # no header row: keep row 1 as data
    else:
        header, body = rows[0], rows[1:]

    names, seen = [], {}
    for i, name in enumerate(header, start=1):
        name = name or f"Col {i}"
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return [names] + body


def to_markdown(rows: list[list[str]]) -> str:
    """'|' inside a cell is escaped so it isn't read as a column border."""
    def line(cells):
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    header, *body = rows
    return "\n".join([line(header), line(["---"] * len(header)), *map(line, body)])


def row_sentences(rows: list[list[str]]) -> list[str]:
    """One 'Column: value; Column: value' string per data row (empty cells skipped)."""
    header, *body = rows
    sentences = []
    for row in body:
        pairs = [f"{name}: {value}" for name, value in zip(header, row) if value]
        if pairs:
            sentences.append("; ".join(pairs))
    return sentences
