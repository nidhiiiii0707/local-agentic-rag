"""Plain text: the whole file is one text element. Text files have no pages."""


def parse_txt(filename: str, data: bytes) -> tuple[list[dict], list[dict]]:
    text = data.decode("utf-8", errors="replace")  # bad bytes become "?" instead of crashing
    if not text.strip():
        return [], []
    return [{"type": "text", "text": text, "metadata": {"source": filename, "page": None}}], []
