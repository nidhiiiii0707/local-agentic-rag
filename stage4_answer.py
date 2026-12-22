"""Stage 4: retrieve chunks, then have the chat model answer from them."""
import sys

from llm import chat
from stage3_search import search

SYSTEM_PROMPT = """You answer questions using only the context provided.
Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- If the context does not contain the answer, reply exactly: "I don't know based on the provided documents."
- After each fact, cite the chunk it came from, like [sample.txt #3].
- Keep answers short and direct."""


def build_context(hits: list[dict]) -> str:
    # The label on each chunk is what the model copies into its citations.
    return "\n\n".join(
        f"[{h['source']} #{h['chunk']}]\n{h['text']}" for h in hits
    )


def answer(question: str, k: int = 3) -> dict:
    hits = search(question, k)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            # Context first, question last: the question is the freshest
            # thing the model reads before it starts writing.
            "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}",
        },
    ]
    return {"answer": chat(messages)["content"], "sources": hits}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python stage4_answer.py "your question"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = answer(question)
    print(f"Question: {question}\n")
    print(f"Answer:\n{result['answer']}\n")
    print("Sources retrieved:")
    for h in result["sources"]:
        print(f"  [{h['source']} #{h['chunk']}] score {h['score']:.3f}: {h['text'][:80]}...")
