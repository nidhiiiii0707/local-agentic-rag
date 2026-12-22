"""Stage 3: embed a question and find the closest stored chunks."""
import json
import sys

from stage1_embed import embed
from stage2_store import get_collection


def search(question: str, k: int = 3) -> list[dict]:
    # Questions get the query prefix; stored chunks got the document prefix.
    query_vector = embed([f"task: search result | query: {question}"])[0]

    collection = get_collection()
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    # Chroma supports many queries at once, so every field is a list of
    # lists. We sent one question, so we take element [0] of each.
    # Cosine distance = 1 - cosine similarity, so we flip it back.
    return [
        to_hit(text, meta, 1 - distance)
        for text, meta, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


def to_hit(text: str, meta: dict, score: float) -> dict:
    return {
        "source": meta["source"],
        "chunk": meta["chunk"],
        # .get() because chunks stored before the ingest layer lack these.
        "page": meta.get("page"),
        "type": meta.get("type", "text"),
        "table_id": meta.get("table_id"),
        "ocr": bool(meta.get("ocr")),  # text read from a page image, not the PDF's text layer
        "text": text,
        "score": score,
    }


def get_table(source: str, table_id: str, score: float) -> list[dict]:
    """Fetch every whole-table chunk of one table, by metadata (no similarity search).

    `score` is copied onto them: they weren't ranked, they came in because
    one of their rows was, so they inherit that row's score.
    """
    found = get_collection().get(
        where={"$and": [{"source": source}, {"table_id": table_id}, {"type": "table"}]},
        include=["documents", "metadatas"],
    )
    hits = [to_hit(text, meta, score) for text, meta in zip(found["documents"], found["metadatas"])]
    return sorted(hits, key=lambda h: h["chunk"])  # keep split pieces in order


def load_tables() -> list[dict]:
    """Every stored table rebuilt from its row chunks' row_json (used by table_query).

    Returns [{"source", "table_id", "page", "label", "table_chunk", "header", "rows"}],
    where rows are {column: cell} dicts in their original order.
    """
    found = get_collection().get(where={"type": {"$in": ["table", "table_row"]}}, include=["metadatas"])
    tables: dict[tuple, dict] = {}
    for meta in found["metadatas"]:
        if not meta.get("table_id"):
            continue  # stored before table_id existed: re-upload the file
        t = tables.setdefault((meta["source"], meta["table_id"]), {
            "source": meta["source"], "table_id": meta["table_id"], "page": meta.get("page"),
            "label": meta.get("table_label", "a table"), "table_chunk": None, "rows": [],
        })
        if meta["type"] == "table":
            # A big table is split into pieces; cite the first one.
            t["table_chunk"] = min(meta["chunk"], t["table_chunk"] or meta["chunk"])
        elif "row_json" in meta:
            t["rows"].append((meta["chunk"], json.loads(meta["row_json"])))

    result = []
    for t in tables.values():
        if t["rows"] and t["table_chunk"] is not None:
            t["rows"] = [row for _, row in sorted(t["rows"], key=lambda r: r[0])]
            t["header"] = list(t["rows"][0])
            result.append(t)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python stage3_search.py "your question"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])  # also works if you forget the quotes
    print(f"Question: {question}\n")
    for rank, hit in enumerate(search(question), start=1):
        print(f"#{rank}  score {hit['score']:.3f}   [{hit['source']} chunk {hit['chunk']}]")
        print(f"    {hit['text'][:200]}...\n")
