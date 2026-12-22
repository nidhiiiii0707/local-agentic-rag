"""Stage 5: an agent that decides for itself when and what to search.

Three steps, each a separate chat() call with one small job:
  1. route   - does this message need the documents, or is it small talk?
  2. decide  - the agent loop: the model calls tools to gather context:
               search_documents (similarity search) or table_query (rank or
               filter table rows, computed in code). Its text replies here
               are thrown away.
  3. answer  - a fresh call with NO tools, using the Stage 4 grounded prompt.
Small models follow one simple instruction far better than many at once.

Every question also produces a trace (see run_agent) saved to traces.jsonl.
"""
import re
import sys
import time
from datetime import datetime

from config import MAX_TOOL_CALLS, SCORE_THRESHOLD, TRACE_PATH
from llm import chat, current_model
from stage3_search import get_table, load_tables, search
from stage4_answer import SYSTEM_PROMPT as ANSWER_PROMPT, build_context
from table_query import run_table_query
from tracing import append_trace

DONT_KNOW = "I don't know based on the provided documents."
CANT_COMPUTE_ANSWER = f"{DONT_KNOW} The tables don't have a column that answers this."

ROUTER_PROMPT = """Classify the user's latest message.
Reply with exactly one word:
DOCS - if it asks for any information, facts, or explanation (including follow-up questions).
CHAT - if it is only a greeting, thanks, goodbye, or small talk with no question about any topic."""

SMALL_TALK_PROMPT = """You are a friendly assistant for questions about the user's documents.
Reply to the user's small talk in one or two short sentences.
Do not state any facts. If it fits, invite them to ask about their documents."""

SEARCH_PROMPT = """Your only job is to gather information by calling tools.
- search_documents: find passages. Use a complete, standalone query. If the question
  refers to earlier messages ("it", "that"), include the actual topic in the query.
- table_query: use it for questions that rank or compare rows of a table, such as
  tallest, largest, smallest, oldest, most recent, first, last, or "more/less than N".
  It computes the answer exactly. "First" or "earliest" means sort lowest;
  "most recent" or "last" means sort highest.
- If the results miss part of the question, you may call a tool again.
- When you have enough, reply with the single word DONE."""

# The model only sees this description, never our Python code.
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": "Search the user's uploaded documents and return the most relevant passages.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A complete, standalone search query in plain words.",
                }
            },
            "required": ["query"],
        },
    },
}

TABLE_TOOL = {
    "type": "function",
    "function": {
        "name": "table_query",
        "description": ("Rank or filter the rows of tables in the user's documents, computed exactly. "
                        "Use for questions like 'which is the tallest', 'which came first', "
                        "'which are larger than 40'."),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {"type": "string",
                           "description": "The table column to rank or filter by, e.g. 'Height (m)' or 'Opened'."},
                "sort": {"type": "string", "enum": ["highest", "lowest", "none"],
                         "description": "highest = largest values first, lowest = smallest first."},
                "limit": {"type": "integer", "description": "How many rows to return. Default 1 when sorting."},
                "condition": {"type": "string",
                              "description": "Optional filter on the same column, like '> 40' or '<= 1900'."},
            },
            "required": ["column"],
        },
    },
}


def is_refusal(answer: str) -> bool:
    """True for the refusal sentence, including small variations from the model."""
    return "don't know" in answer.lower().replace("’", "'")  # also match a curly apostrophe


def search_documents(query: str) -> tuple[str, list[dict], int]:
    """Run the search, drop weak hits.

    Returns (text for the model, hits kept, number of hits dropped by the cutoff).
    """
    hits = search(query)
    kept = [h for h in hits if h["score"] >= SCORE_THRESHOLD]
    dropped = len(hits) - len(kept)
    if not kept:
        return "No relevant results found in the documents.", [], dropped
    return build_context(kept), kept, dropped


def record_search(trace: dict, query: str, kept: list[dict], dropped: int,
                  seconds: float, fallback: bool = False) -> None:
    trace["searches"].append({
        "query": query,
        "fallback": fallback,
        "kept": [{"chunk": f"{h['source']} #{h['chunk']}", "type": h["type"],
                  "page": h["page"], "score": round(h["score"], 3)} for h in kept],
        "filtered_out": dropped,
        "seconds": round(seconds, 3),
    })


# ---------- Step 1: route ----------
def route(question: str, history: list[dict]) -> str:
    """Return "chat" for small talk, "docs" otherwise."""
    reply = chat([
        {"role": "system", "content": ROUTER_PROMPT},
        *history,
        {"role": "user", "content": question},
    ])["content"].upper()
    # Only accept a clear CHAT. Anything unclear goes to the documents,
    # because wrongly searching is harmless and wrongly skipping is not.
    return "chat" if "CHAT" in reply and "DOCS" not in reply else "docs"


def small_talk(question: str, history: list[dict]) -> str:
    return chat([{"role": "system", "content": SMALL_TALK_PROMPT}, *history,
                 {"role": "user", "content": question}])["content"]


# ---------- Step 2: decide what to search or compute ----------
def chunk_key(h: dict) -> str:
    """Identity of a chunk, so repeats count once.

    A computed result shares its citation label with the whole-table chunk,
    so its key also includes its text (a different query = a different result).
    """
    key = f"{h['source']}#{h['chunk']}"
    return f"{key}#query:{h['text']}" if h["type"] == "table_query" else key


def call_tool(name: str, args: dict, question: str, trace: dict) -> tuple[str, list[dict]]:
    """Run one tool call. Returns (text for the model, chunks for the answer step)."""
    started = time.perf_counter()
    if name == "search_documents":
        # Small models sometimes leave out the argument; fall back to the question.
        query = args.get("query") or question
        result, hits, dropped = search_documents(query)
        record_search(trace, query, hits, dropped, time.perf_counter() - started)
        return result, hits
    if name == "table_query":
        result, hits = run_table_query(args, load_tables())
        trace["table_queries"].append({"args": args, "ok": bool(hits), "result": result,
                                       "seconds": round(time.perf_counter() - started, 3)})
        return result, hits
    return f"Unknown tool: {name}", []


def gather_chunks(question: str, history: list[dict], verbose: bool, trace: dict) -> list[dict]:
    messages = [{"role": "system", "content": SEARCH_PROMPT}, *history,
                {"role": "user", "content": question}]
    found: dict[str, dict] = {}
    calls = 0
    nothing_new_streak = 0  # tool calls in a row that added no new chunks

    while calls < MAX_TOOL_CALLS and nothing_new_streak < 2:
        reply = chat(messages, tools=[SEARCH_TOOL, TABLE_TOOL])
        messages.append(reply)
        if not reply["tool_calls"]:
            break  # the model is done gathering

        for call in reply["tool_calls"]:
            calls += 1
            name, args = call["function"]["name"], call["function"]["arguments"]
            result, hits = call_tool(name, args, question, trace)

            new = [h for h in hits if chunk_key(h) not in found]
            for h in new:
                found[chunk_key(h)] = h
            nothing_new_streak = 0 if new else nothing_new_streak + 1

            if verbose:
                print(f"  [tool #{calls}] {name}({args})")
                for h in hits:
                    print(f"      kept [{h['source']} #{h['chunk']}] {h['type']} score {h['score']:.3f}")
                if not hits:
                    print(f"      {result[:200]}")
                if nothing_new_streak >= 2:
                    print("      two calls in a row found nothing new, stopping")
            messages.append({"role": "tool", "tool_name": name, "content": result})

    # Safety net: the router said this needs the documents, so if the model
    # never called the tool, search once with the user's own words.
    if calls == 0:
        started = time.perf_counter()
        _, hits, dropped = search_documents(question)
        record_search(trace, question, hits, dropped, time.perf_counter() - started, fallback=True)
        for h in hits:
            found[chunk_key(h)] = h
        if verbose:
            print(f"  [search #1, fallback] query={question!r} -> kept {len(hits)} chunk(s)")

    return list(found.values())


# ---------- Step 2b: parent retrieval ----------
def add_parent_tables(chunks: list[dict], trace: dict, verbose: bool) -> list[dict]:
    """For each table a retrieved row belongs to, add the whole table once.

    A row answers "height of Hollin Sound?", but "which is tallest?" needs
    every row. Search finds rows well; this brings their table along.
    """
    # A table_query result carries its table's label, so a table that was
    # already computed over is not added again in full. That is deliberate:
    # with all 12 rows next to the computed answer, a small model may redo
    # the comparison itself, and get it wrong.
    have = {f"{h['source']}#{h['chunk']}" for h in chunks}
    best_row_score: dict[tuple, float] = {}  # (source, table_id) -> best score among its rows
    for h in chunks:
        if h["type"] == "table_row" and h.get("table_id"):
            key = (h["source"], h["table_id"])
            best_row_score[key] = max(best_row_score.get(key, 0.0), h["score"])

    added = []
    for (source, table_id), score in best_row_score.items():
        for t in get_table(source, table_id, score):
            label = f"{t['source']}#{t['chunk']}"
            if label not in have:  # the table may already have been found by search
                have.add(label)
                added.append(t)

    trace["parents_added"] = [f"{t['source']} #{t['chunk']}" for t in added]
    if verbose and added:
        print(f"  [parents] added whole table(s): {trace['parents_added']}")
    return chunks + added


# ---------- Step 3: answer from the chunks ----------
# Matches citations like "[sample.txt #3]", plus any spaces before them.
CITATION = re.compile(r"\s*\[([^\[\]]+?) #(\d+)\]")


def clean_citations(answer: str, chunks: list[dict]) -> str:
    """Delete citations that point at chunks we never retrieved."""
    valid = {f"{h['source']} #{h['chunk']}" for h in chunks}

    def keep_or_drop(m: re.Match) -> str:
        return m.group(0) if f"{m.group(1)} #{m.group(2)}" in valid else ""

    return CITATION.sub(keep_or_drop, answer).strip()


def write_answer(question: str, history: list[dict], chunks: list[dict]) -> str:
    if not chunks:
        # Nothing passed the cutoff: refuse in code, without asking the model.
        return DONT_KNOW
    answer = chat([
        {"role": "system", "content": ANSWER_PROMPT},
        *history,  # so follow-ups like "when did that happen?" make sense
        {"role": "user", "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"},
    ])["content"]
    return clean_citations(answer, chunks)


# ---------- The whole agent, with tracing ----------
def timed(trace: dict, step: str, fn, *args):
    """Call fn(*args) and store how long it took under trace["latency_s"][step]."""
    started = time.perf_counter()
    try:
        return fn(*args)
    finally:
        trace["latency_s"][step] = round(time.perf_counter() - started, 3)


def run_agent(question: str, history: list[dict] | None = None, verbose: bool = False,
              trace_file: str | None = TRACE_PATH, trace_extra: dict | None = None) -> dict:
    """history = earlier {"role": "user"/"assistant", "content": ...} turns.

    Returns {"answer", "sources", "searched", "trace"}. The trace is also
    appended to `trace_file` (pass None to skip saving). `trace_extra` adds
    fields to the trace, e.g. which multi-question message this came from.
    """
    history = history or []
    trace = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "model": current_model(),
        "history_turns": len(history) // 2,
        "route": None,
        "searches": [],
        "table_queries": [],  # each table_query call: args, ok, result
        "parents_added": [],  # whole tables added because one of their rows was found
        # None, "code" (nothing passed the cutoff), "cannot_compute" (every
        # table_query failed) or "model" (the answer step refused)
        "refusal": None,
        "answer": None,
        "latency_s": {},
        **(trace_extra or {}),
    }
    started = time.perf_counter()
    try:
        decision = timed(trace, "route", route, question, history)
        trace["route"] = decision
        if verbose:
            print(f"  [router] {decision}")

        if decision == "chat":
            answer = timed(trace, "answer", small_talk, question, history)
            chunks = []
        else:
            chunks = timed(trace, "search", gather_chunks, question, history, verbose, trace)
            queries = trace["table_queries"]
            if queries and not any(q["ok"] for q in queries):
                # The agent judged this a ranking/comparison question, but no
                # table column could answer it. Refuse rather than let the
                # model compare rows by eye.
                trace["refusal"] = "cannot_compute"
                trace["answer"] = CANT_COMPUTE_ANSWER
                return {"answer": CANT_COMPUTE_ANSWER, "sources": [], "searched": True, "trace": trace}

            chunks = add_parent_tables(chunks, trace, verbose)
            # Computed results first: the answer step should read them before anything else.
            chunks.sort(key=lambda h: h["type"] != "table_query")
            answer = timed(trace, "answer", write_answer, question, history, chunks)
            if is_refusal(answer):
                trace["refusal"] = "model" if chunks else "code"

        trace["answer"] = answer
        return {"answer": answer, "sources": chunks, "searched": decision == "docs", "trace": trace}
    except Exception as e:
        trace["error"] = f"{type(e).__name__}: {e}"  # e.g. Ollama not running
        raise
    finally:
        # Runs on success AND on error, so failed questions are logged too.
        trace["latency_s"]["total"] = round(time.perf_counter() - started, 3)
        if trace_file:
            append_trace(trace, trace_file)


def print_result(result: dict) -> None:
    labels = [f"{h['source']} #{h['chunk']}" for h in result["sources"]]
    print(f"\nAnswer: {result['answer']}")
    print(f"(searched: {result['searched']}, sources used: {labels or 'none'})\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # One-shot: python stage5_agent.py "question"
        print_result(run_agent(" ".join(sys.argv[1:]), verbose=True))
    else:
        # Chat mode keeps history, so you can test follow-up questions.
        print("Chat mode. Type a question, or 'quit' to exit.")
        history = []
        while (question := input("\nYou: ").strip()).lower() not in ("quit", "exit"):
            if not question:
                continue
            result = run_agent(question, history, verbose=True)
            print_result(result)
            # Only the visible conversation goes into history, not tool messages.
            history += [{"role": "user", "content": question},
                        {"role": "assistant", "content": result["answer"]}]
