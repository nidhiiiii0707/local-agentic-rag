"""Stage 1: turn text into an embedding vector with EmbeddingGemma."""
import ollama

from config import EMBED_MODEL


def embed(texts: list[str]) -> list[list[float]]:
    """Return one vector per input text.

    ollama.embed accepts a list, so we can embed many chunks in one call
    (we'll rely on that in Stage 2).
    """
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return response.embeddings


if __name__ == "__main__":
    sentences = [
        "The cat sat on the mat.",
        "A kitten was resting on the rug.",
        "Quarterly revenue grew by 12 percent.",
    ]
    vectors = embed(sentences)

    for text, vec in zip(sentences, vectors):
        print(f"{text!r}")
        print(f"  length: {len(vec)}   first 5: {[round(x, 4) for x in vec[:5]]}")

    # Quick check that the vectors mean something. Ollama returns
    # unit-length vectors, so the dot product equals cosine similarity
    # (1.0 = same direction, near 0 = unrelated).
    def similarity(a, b):
        return sum(x * y for x, y in zip(a, b))

    print("\ncat vs kitten :", round(similarity(vectors[0], vectors[1]), 3))
    print("cat vs revenue:", round(similarity(vectors[0], vectors[2]), 3))
