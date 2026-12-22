"""Phase A demo: answer the same question from old-style and new-style chunks.

Old: pypdf text of the whole PDF -> fixed-size chunks (what Stage 6 did).
New: pdfplumber elements -> text chunks + one Markdown chunk per table.

Both sides use the same search (cosine similarity, top 3) and the same
Stage 4 answer prompt, done in memory so your database isn't touched.
Only the parsing and chunking differ.

Run: python phaseA_compare.py test_table.pdf "What was the range of Juniper Ledge?"
"""
import sys
from pathlib import Path

from pypdf import PdfReader

from ingest import chunk_elements, chunk_text, parse_file
from llm import chat
from stage1_embed import embed
from stage4_answer import SYSTEM_PROMPT


def old_chunks(path: str) -> list[str]:
    text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return chunk_text(text)


def new_chunks(path: str) -> list[str]:
    p = Path(path)
    return [c["text"] for c in chunk_elements(parse_file(p.name, p.read_bytes())[0])]


def ask(chunks: list[str], question: str, k: int = 3) -> None:
    vectors = embed([f"title: none | text: {c}" for c in chunks])
    q = embed([f"task: search result | query: {question}"])[0]
    # Vectors are unit length, so the dot product is the cosine similarity.
    scores = [sum(a * b for a, b in zip(q, v)) for v in vectors]
    top = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]

    for i in top:
        preview = chunks[i][:90].replace("\n", " ")
        print(f"  chunk {i} (score {scores[i]:.3f}): {preview}...")
    context = "\n\n".join(f"[doc #{i}]\n{chunks[i]}" for i in top)
    answer = chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ])["content"]
    print(f"  ANSWER: {answer}\n")


if __name__ == "__main__":
    path, question = sys.argv[1], " ".join(sys.argv[2:])
    print(f"Question: {question}\n")
    for name, chunks in [("OLD (pypdf + fixed chunks)", old_chunks(path)),
                         ("NEW (pdfplumber + table chunks)", new_chunks(path))]:
        print(f"{name}: {len(chunks)} chunks")
        ask(chunks, question)
