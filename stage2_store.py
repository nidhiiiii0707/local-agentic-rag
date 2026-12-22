"""Stage 2: embed chunks and store them in ChromaDB.

Parsing and chunking live in the ingest/ package; this file only stores.
"""
import sys
from collections import Counter
from pathlib import Path

import chromadb

from config import COLLECTION_NAME, DB_PATH
from ingest import chunk_elements, parse_file
from stage1_embed import embed


def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    # "cosine" makes Chroma rank results by the same similarity we used in
    # Stage 1. We always pass our own vectors, so Chroma's built-in
    # embedding model is never used.
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def store_chunks(source: str, chunks: list[dict]) -> int:
    """Embed and store chunks from ingest.chunk_elements(). Returns chunk count."""
    if not chunks:
        return 0

    # EmbeddingGemma was trained with this prefix on documents.
    # It slightly improves search quality. We store the plain text.
    # Embedding happens BEFORE deleting, so if Ollama is down the old
    # version of the file stays in the database.
    vectors = embed([f"title: none | text: {c['text']}" for c in chunks])

    collection = get_collection()
    # No duplicates: remove this file's old chunks before adding the new ones.
    # This also cleans up correctly if the file got shorter since last time.
    collection.delete(where={"source": source})
    collection.add(
        ids=[f"{source}::{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=vectors,
        # Chroma metadata can't hold None, so drop empty fields (e.g. page for .txt).
        metadatas=[
            {**{k: v for k, v in c["metadata"].items() if v is not None}, "chunk": i}
            for i, c in enumerate(chunks)
        ],
    )
    return len(chunks)


def store_document(path: str) -> int:
    """Parse, chunk and store a file from disk (used by the command line below)."""
    p = Path(path)
    elements, _ = parse_file(p.name, p.read_bytes())
    return store_chunks(p.name, chunk_elements(elements))


def list_documents() -> dict[str, int]:
    """Return {filename: number of chunks} for everything in the database."""
    metadatas = get_collection().get(include=["metadatas"])["metadatas"]
    return dict(Counter(m["source"] for m in metadatas))


def clear_all() -> None:
    collection = get_collection()
    ids = collection.get()["ids"]
    if ids:
        collection.delete(ids=ids)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "sample.txt"
    n = store_document(path)
    collection = get_collection()
    print(f"Stored {n} chunks from {path}. Collection now holds {collection.count()} chunks.")

    # Read one chunk back from the database to show what's stored.
    item = collection.get(ids=[f"{Path(path).name}::{min(1, n - 1)}"],
                          include=["documents", "metadatas", "embeddings"])
    print("\nExample stored chunk:")
    print("  id:      ", item["ids"][0])
    print("  metadata:", item["metadatas"][0])
    print("  vector:  ", len(item["embeddings"][0]), "numbers, starting", [round(float(x), 4) for x in item["embeddings"][0][:3]])
    print("  text:    ", item["documents"][0])
