"""table_query: rank or filter stored table rows, computed in code.

The model decides WHEN to use this and which column it means. The
comparing and sorting happen here, because small models can't reliably
find the largest of 12 numbers by reading them.

Nothing in this file calls a model or the database, so it is easy to test.
"""
import difflib
import operator
import re

MAX_ROWS = 20  # keep the answer step's context small
CANT_COMPUTE = "Can't compute: "

# One number: "26", "-3.5", "1,250", "1,250.75", ".5"
_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")
_CONDITION = re.compile(r"^\s*(>=|<=|!=|=|>|<)\s*(.+?)\s*$")
_OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le,
        "=": operator.eq, "!=": operator.ne}
_SORT_WORDS = {
    "highest": "highest", "desc": "highest", "descending": "highest", "max": "highest",
    "largest": "highest", "top": "highest",
    "lowest": "lowest", "asc": "lowest", "ascending": "lowest", "min": "lowest",
    "smallest": "lowest", "bottom": "lowest",
}


def parse_number(cell: str | None) -> float | None:
    """Read one number from a cell, ignoring units and symbols.

    "26" -> 26, "1,250 m" -> 1250, "3,5" -> 3.5, "12%" -> 12, "€1,200.50" -> 1200.5.
    Blank -> None. Two numbers ("Fl(2) W 10s", "10-12") -> None: ambiguous, so not guessed.
    """
    found = _NUMBER.findall(cell or "")
    if len(found) != 1:
        return None
    s = found[0]
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")  # thousands separators: 1,250 / 12,345,678
    elif s.count(",") == 1 and "." not in s:
        s = s.replace(",", ".")  # decimal comma: 3,5
    elif "," in s:
        return None  # something like 1,2,3
    try:
        return float(s)
    except ValueError:
        return None


def _norm(name: str) -> str:
    """'Height (m)' -> 'height'. Units in brackets and punctuation are ignored."""
    name = re.sub(r"\(.*?\)|\[.*?\]", " ", name.lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name).split())


def match_column(asked: str, header: list[str]) -> tuple[str | None, str]:
    """Find the column the model meant. Returns (column, "") or (None, reason)."""
    a = _norm(asked)
    if not a:
        return None, "no column name was given"
    exact = [h for h in header if _norm(h) == a or h.strip().lower() == asked.strip().lower()]
    if len(exact) == 1:
        return exact[0], ""
    # Word overlap: "height in metres" -> "Height (m)", "year opened" -> "Opened".
    words = set(a.split())
    overlap = [h for h in header
               if _norm(h) and (set(_norm(h).split()) <= words or words <= set(_norm(h).split()))]
    if len(overlap) == 1:
        return overlap[0], ""
    if len(overlap) > 1:
        return None, f"'{asked}' is ambiguous (could be {', '.join(overlap)})"
    # Small typos: "heigth" -> "height".
    close = difflib.get_close_matches(a, [_norm(h) for h in header], n=1, cutoff=0.8)
    if close:
        return next(h for h in header if _norm(h) == close[0]), ""
    return None, f"no column matches '{asked}'"


def compute(table: dict, column: str, sort: str = "none", limit: int | None = None,
            condition: str | None = None) -> tuple[bool, str]:
    """Filter and/or sort one table by `column`. Returns (ok, text)."""
    rows = table["rows"]
    cells = [(r.get(column) or "").strip() for r in rows]
    values = [parse_number(c) for c in cells]
    non_blank = [i for i, c in enumerate(cells) if c]
    is_numeric = bool(non_blank) and sum(values[i] is not None for i in non_blank) / len(non_blank) >= 0.8
    not_numeric = (f"Can't compute: column '{column}' is not numeric "
                   f"(e.g. '{cells[non_blank[0]] if non_blank else ''}').")

    selected = list(range(len(rows)))
    steps = []

    if condition:
        m = _CONDITION.match(condition)
        if not m:
            return False, f"Can't compute: condition '{condition}' should look like '> 40' or '= some value'."
        op, raw = m.groups()
        target = parse_number(raw)
        if op in ("=", "!=") and (target is None or not is_numeric):
            want = raw.strip().strip("'\"").lower()  # text comparison, ignoring case
            selected = [i for i in selected if (cells[i].lower() == want) == (op == "=")]
        else:
            if not is_numeric:
                return False, not_numeric
            if target is None:
                return False, f"Can't compute: '{raw}' in the condition is not a number."
            selected = [i for i in selected if values[i] is not None and _OPS[op](values[i], target)]
        steps.append(f'rows where "{column}" {op} {raw}: {len(selected)} of {len(rows)} match')

    if sort in ("highest", "lowest"):
        if not is_numeric:
            return False, not_numeric
        skipped = sum(values[i] is None for i in selected)
        selected = sorted((i for i in selected if values[i] is not None),
                          key=lambda i: values[i], reverse=(sort == "highest"))
        n = max(1, min(limit or (len(selected) if condition else 1), MAX_ROWS))
        if len(selected) > n:
            cut = values[selected[n - 1]]
            # Keep ties: if two stations are both 46 m, "tallest" must show both.
            selected = selected[:n] + [i for i in selected[n:] if values[i] == cut]
        steps.append(f'sorted by "{column}", {sort} first, showing {len(selected)}'
                     + (f" ({skipped} blank or non-numeric rows skipped)" if skipped else ""))
    elif not condition:
        return False, "Can't compute: give a sort (highest or lowest) or a condition such as '> 40'."
    else:
        selected = selected[:MAX_ROWS]

    lines = [f"Computed exactly in code from {table['label']}. Use these results as given; do not recompute.",
             f"Query: {'; '.join(steps)}."]
    if selected:
        lines.append("Result:")
        for rank, i in enumerate(selected, start=1):
            lines.append(f"{rank}. " + "; ".join(f"{k}: {v}" for k, v in rows[i].items() if v))
    else:
        lines.append("Result: no rows match.")
    return True, "\n".join(lines)


def run_table_query(args: dict, tables: list[dict]) -> tuple[str, list[dict]]:
    """Run the tool on every table that has the requested column.

    Returns (text for the agent, result chunks for the answer step).
    No chunks means "can't compute".
    """
    column = str(args.get("column") or "")
    sort = _SORT_WORDS.get(str(args.get("sort") or "none").strip().lower(), "none")
    try:
        limit = int(args["limit"]) if args.get("limit") not in (None, "") else None
    except (TypeError, ValueError):
        limit = None  # small models sometimes send "one" or "all"
    condition = str(args["condition"]) if args.get("condition") else None

    if not tables:
        return "Can't compute: the documents contain no tables.", []

    chunks, problems = [], []
    for t in tables:
        col, why = match_column(column, t["header"])
        if col is None:
            problems.append(f"In {t['label']}: {why}. Its columns are: {', '.join(t['header'])}.")
            continue
        ok, text = compute(t, col, sort, limit, condition)
        if not ok:
            problems.append(f"In {t['label']}: {text.removeprefix(CANT_COMPUTE)}")
            continue
        chunks.append({
            "source": t["source"], "chunk": t["table_chunk"], "page": t["page"],
            "type": "table_query", "table_id": t["table_id"], "text": text,
            "score": 1.0,  # not a similarity: it was computed, not searched
        })

    if chunks:
        return "\n\n".join(c["text"] for c in chunks), chunks
    return ("Can't compute. " + " ".join(problems) +
            " Retry only if one of these columns means exactly what the user asked; otherwise reply DONE."), []
