"""Messages with several questions: split them, answer each one separately, combine.

Why not answer them in one agent run? One run shares one tool budget and
one answer step across all questions: a question can run out of tool
calls before it is searched, and one "I don't know" marks the whole
message as a refusal (hiding the sources of the parts that were answered).
Separate runs give every question its own budget, sources and refusal.

Splitting is the risky part (a model could merge, drop or invent
questions), so it is guarded:
  1. Only messages that LOOK like several questions are split at all.
  2. One small model call extracts the questions.
  3. Code checks each extracted question is made of the user's own words.
  4. Otherwise: split on "?" by rule; otherwise: treat as one question.
"""
import json
import re
import time

from config import MAX_QUESTIONS, SPLIT_QUESTIONS, TRACE_PATH
from llm import chat
from stage5_agent import run_agent

SPLIT_PROMPT = """List every separate question in the user's message.
- Copy each question's wording from the message. Leave out notes, instructions or
  expected answers that are not questions.
- Do not answer the questions and do not add questions that are not in the message.
- If part of a sentence is its own question ("... and when was X built?"), write it
  out as a complete question.
Reply with only a JSON array of strings, like ["First question?", "Second question?"]."""

_QUESTION_WORD = r"(what|which|who|whom|whose|when|where|why|how|is|are|was|were|do|does|did|can|could)"
# "... and when was ...", "...; what is ..." inside one sentence
_JOINED = re.compile(rf"(\band\b|;)\s+{_QUESTION_WORD}\b", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "are", "was",
         "were", "it", "its", "this", "that", "what", "which", "who", "when", "where", "how", "why",
         "do", "does", "did", "with", "by", "from", "as", "be"}


def looks_like_several(message: str) -> bool:
    """Cheap gate, so ordinary single questions never pay for a split call."""
    return message.count("?") >= 2 or bool(_JOINED.search(message))


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def is_faithful(question: str, message: str) -> bool:
    """At least 70% of the question's meaningful words appear in the message.

    Lets the splitter add a missing subject ("when was it built" ->
    "when was Kestrel Isle built") but rejects invented questions.
    """
    words = _content_words(question)
    return bool(words) and len(words & _content_words(message)) / len(words) >= 0.7


def _valid(questions, message: str) -> bool:
    return (isinstance(questions, list) and 2 <= len(questions) <= MAX_QUESTIONS
            and all(isinstance(q, str) and q.strip() and is_faithful(q, message) for q in questions))


def model_split(message: str) -> list | None:
    reply = chat([{"role": "system", "content": SPLIT_PROMPT},
                  {"role": "user", "content": message}])["content"]
    start, end = reply.find("["), reply.rfind("]")  # models sometimes wrap JSON in text
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None


def rule_split(message: str) -> list[str]:
    """Every piece ending in '?' becomes a question: its last line, minus quotes and bullets."""
    questions = []
    for piece in message.split("?")[:-1]:
        lines = piece.strip().splitlines()
        line = lines[-1] if lines else ""
        line = line.strip().lstrip("-*•\"'“”").strip()
        line = re.sub(r"^\d+[.)]\s*", "", line)  # "1. What..." -> "What..."
        if line:
            questions.append(line + "?")
    return questions


def split_questions(message: str) -> tuple[list[str], str]:
    """Return (questions, method). method is "single", "model" or "rule"."""
    if not SPLIT_QUESTIONS or not looks_like_several(message):
        return [message], "single"
    questions = model_split(message)
    if _valid(questions, message):
        return [q.strip() for q in questions], "model"
    questions = rule_split(message)
    if _valid(questions, message):
        return questions, "rule"
    return [message], "single"


def run_message(message: str, history: list[dict] | None = None, verbose: bool = False,
                trace_file: str | None = TRACE_PATH) -> dict:
    """Answer a user message that may hold several questions.

    Returns {"answer", "sources", "searched", "parts", "split"}. Each part is
    {"question", "answer", "sources", "searched", "trace"}: its own sources
    and its own refusal. For a single question, parts has one entry.
    """
    history = history or []
    started = time.perf_counter()
    questions, method = split_questions(message)
    split_seconds = round(time.perf_counter() - started, 3)
    if verbose and len(questions) > 1:
        print(f"  [split:{method}] {questions}")

    parts, turns = [], list(history)
    for k, question in enumerate(questions, start=1):
        extra = ({} if len(questions) == 1 else
                 {"message": message, "part": f"{k}/{len(questions)}", "split_method": method,
                  "split_s": split_seconds if k == 1 else 0})
        r = run_agent(question, turns, verbose, trace_file, trace_extra=extra)
        parts.append({"question": question, **r})
        # Later questions may refer to earlier ones ("when was it automated?").
        turns += [{"role": "user", "content": question}, {"role": "assistant", "content": r["answer"]}]

    if len(parts) == 1:
        return {**parts[0], "parts": parts, "split": method}
    return {
        "answer": "\n\n".join(f"**{p['question']}**\n{p['answer']}" for p in parts),
        "sources": [h for p in parts for h in p["sources"]],
        "searched": any(p["searched"] for p in parts),
        "parts": parts,
        "split": method,
    }
