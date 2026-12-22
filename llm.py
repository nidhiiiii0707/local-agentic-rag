"""The only place that talks to a chat model.

Everything else calls chat(). To switch to a hosted API later, change
this file (and CHAT_MODEL); nothing else in the project needs to move.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import ollama

from config import CHAT_MODEL

# The model for the code currently running. A ContextVar (not a global) so
# that, in Streamlit, one browser session switching models doesn't switch
# it for every other session sharing this Python process.
_current_model: ContextVar[str] = ContextVar("chat_model", default=CHAT_MODEL)


@contextmanager
def use_model(name: str):
    """Inside `with use_model("qwen2.5:7b"):`, every chat() call uses that model."""
    token = _current_model.set(name)
    try:
        yield
    finally:
        _current_model.reset(token)  # back to the previous model, even after an error


def current_model() -> str:
    return _current_model.get()


def list_chat_models() -> list[str]:
    """Installed Ollama models that can chat AND call tools (the agent needs both).

    This excludes embedding models like embeddinggemma.
    """
    names = []
    for m in ollama.list().models:
        capabilities = ollama.show(m.model).capabilities or []
        if "completion" in capabilities and "tools" in capabilities:
            names.append(m.model)
    return sorted(names)


def chat(messages: list[dict], tools: list[dict] | None = None) -> dict:
    """Send messages (and optionally tool definitions); return the reply.

    The reply is a plain dict in the same shape as the messages we send:
        {"role": "assistant", "content": "...", "tool_calls": [...]}
    so the caller can append it straight back onto the conversation.
    Each tool call looks like {"function": {"name": ..., "arguments": {...}}}.
    """
    response = ollama.chat(
        model=current_model(),
        messages=messages,
        tools=tools,
        # Low temperature = less creative, more literal. For answering from
        # documents we want the model to stick to the text.
        options={"temperature": 0},
    )
    msg = response.message
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {"function": {"name": c.function.name, "arguments": dict(c.function.arguments)}}
            for c in (msg.tool_calls or [])
        ],
    }
