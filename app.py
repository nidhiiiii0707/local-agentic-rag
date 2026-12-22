"""Stage 6: Streamlit UI. Run with:  streamlit run app.py

Streamlit re-runs this whole file from top to bottom on every click or
message. Anything that must survive a re-run lives in st.session_state.
"""
from collections import Counter

import streamlit as st
from ollama import ResponseError

from config import CHAT_MODEL, TRACE_PATH
from ingest import SUPPORTED_TYPES, chunk_elements, page_report, parse_file
from llm import list_chat_models, use_model
from multi_question import run_message
from stage2_store import clear_all, list_documents, store_chunks
from stage5_agent import is_refusal
from tracing import load_traces

OLLAMA_DOWN = ("Can't reach Ollama. Start the Ollama app (or run `ollama serve` "
               "in a terminal), then try again.")

st.set_page_config(page_title="Local RAG Chat", page_icon="📄")


def show_reply(msg: dict) -> None:
    """An assistant message: one answer, or one block per question it held.

    Each question shows its own answer and its own Sources, so a refusal on
    one question doesn't hide the sources of another.
    """
    parts = msg.get("parts") or []
    if len(parts) <= 1:
        st.markdown(msg["content"])
        show_sources(msg)
        return
    for p in parts:
        st.markdown(f"**{p['question']}**")
        st.markdown(p["answer"])
        show_sources({"content": p["answer"], "sources": p["sources"], "searched": p["searched"]})


def show_sources(msg: dict) -> None:
    """Sources expander under an answer, unless there's nothing worth showing."""
    if not msg.get("searched") or not msg.get("sources") or is_refusal(msg["content"]):
        return
    hits = sorted(msg["sources"], key=lambda h: h["score"], reverse=True)
    with st.expander(f"Sources ({len(hits)})"):
        for h in hits:
            page = f", p.{h['page']}" if h.get("page") else ""  # .txt files have no pages
            if h.get("ocr"):
                page += ", OCR"  # read from a page image: worth double-checking numbers
            if h.get("type") == "table_query":
                # Computed, not searched: a similarity score would be meaningless here.
                st.markdown(f"**{h['source']}{page}, computed from table**, chunk {h['chunk']}")
                st.text(h["text"])
                continue
            kind = h.get("type", "text").replace("_", " ")     # "table_row" -> "table row"
            st.markdown(f"**{h['source']}{page}, {kind}**, "
                        f"chunk {h['chunk']}, score {h['score']:.3f}")
            if h.get("type") == "table":
                st.markdown(h["text"])  # tables are Markdown, so render them as tables
            else:
                st.text(h["text"])  # st.text shows it as-is, without markdown formatting


def index_files(files) -> list[tuple[str, str]]:
    """Store uploaded files. Returns (kind, message) pairs for the sidebar."""
    report = []
    for f in files:
        try:
            elements, pages = parse_file(f.name, f.getvalue())  # OCRs scanned pages
        except Exception as e:  # damaged or password-protected PDFs end up here
            report.append(("warning", f"{f.name}: couldn't read this file ({e})."))
            continue
        summary, warnings = page_report(pages)  # e.g. "12 pages: 10 text, 2 OCR, 0 failed"
        report += [("warning", f"{f.name}: {w}") for w in warnings]
        if not elements:
            report.append(("warning", f"{f.name}: no readable text found, even with OCR"
                                      f"{f' ({summary})' if summary else ''}."))
            continue
        chunks = chunk_elements(elements)
        try:
            n = store_chunks(f.name, chunks)
        except ConnectionError:
            report.append(("error", OLLAMA_DOWN))
            break  # every other file would fail the same way
        counts = Counter(c["metadata"]["type"].replace("_", " ") for c in chunks)
        detail = ", ".join(f"{v} {k}" for k, v in counts.items())  # e.g. "3 text, 1 table, 12 table row"
        report.append(("success", f"{f.name}: {summary + '. ' if summary else ''}"
                                  f"Stored {n} chunks ({detail})."))
    return report


def show_traces(limit: int = 20) -> None:
    """Newest first. Each trace is a collapsed summary line you can open."""
    st.title("Traces")
    st.caption(f"The last {limit} questions from {TRACE_PATH}, newest first.")
    traces = load_traces(TRACE_PATH, limit)
    if not traces:
        st.info("No traces yet. Ask something in Chat first.")
        return

    for t in reversed(traces):
        if t.get("error"):
            outcome = "error"
        elif t.get("route") == "chat":
            outcome = "small talk"
        else:
            outcome = {"code": "refused: nothing passed cutoff",
                       "cannot_compute": "refused: can't compute from tables",
                       "model": "refused by model"}.get(t.get("refusal"), "answered")
        latency = t.get("latency_s", {})
        part = f"[part {t['part']}] " if t.get("part") else ""  # one question of a multi-question message
        title = (f"{t['timestamp'].replace('T', ' ')} | {part}{t['question'][:60]} | "
                 f"{outcome} | {t.get('model', '?')} | {latency.get('total', 0):.1f}s")

        with st.expander(title):
            steps = ", ".join(f"{k} {v:.2f}s" for k, v in latency.items())
            st.markdown(f"**Router:** {t.get('route')}  \n**Latency:** {steps}")
            for i, s in enumerate(t.get("searches", []), start=1):
                tag = " (fallback)" if s["fallback"] else ""
                st.markdown(f"**Search {i}{tag}:** `{s['query']}`, kept {len(s['kept'])}, "
                            f"filtered out {s['filtered_out']}, {s['seconds']:.2f}s")
                if s["kept"]:
                    st.table(s["kept"])
            for q in t.get("table_queries", []):
                status = "computed" if q["ok"] else "can't compute"
                st.markdown(f"**table_query** `{q['args']}`: {status}, {q['seconds']:.2f}s")
                st.text(q["result"])
            if t.get("parents_added"):
                st.markdown(f"**Whole tables added for retrieved rows:** {', '.join(t['parents_added'])}")
            if t.get("error"):
                st.error(t["error"])
            st.markdown(f"**Answer:** {t.get('answer')}")


# ---------- Sidebar: documents ----------
# Ollama reads a name without a tag as ":latest" ("llama3.2" = "llama3.2:latest").
DEFAULT_MODEL = CHAT_MODEL if ":" in CHAT_MODEL else f"{CHAT_MODEL}:latest"


@st.cache_data(ttl=60)  # asking Ollama on every re-run would be wasteful
def chat_model_options() -> list[str]:
    try:
        models = list_chat_models()
    except ConnectionError:
        models = []  # Ollama down: the chat will show the error when used
    return models if DEFAULT_MODEL in models else [DEFAULT_MODEL, *models]


with st.sidebar:
    view = st.radio("View", ["Chat", "Traces"], horizontal=True)
    options = chat_model_options()
    # key= stores the choice in st.session_state, so it is kept per browser session.
    model = st.selectbox("Chat model", options, index=options.index(DEFAULT_MODEL), key="chat_model",
                         help="Installed Ollama models that support tool calling. "
                              "Larger models answer better but slower on a 6 GB GPU.")
    st.header("Documents")
    files = st.file_uploader("Upload PDF or .txt files", type=SUPPORTED_TYPES,
                             accept_multiple_files=True)
    # Indexing runs on a button press, not on upload. Otherwise every re-run
    # (each chat message) would embed the same files again.
    if st.button("Add to knowledge base", disabled=not files, type="primary"):
        with st.spinner("Reading and embedding..."):
            st.session_state.report = index_files(files)
    for kind, text in st.session_state.get("report", []):
        getattr(st, kind)(text)  # st.success / st.warning / st.error

    st.subheader("In the database")
    docs = list_documents()
    if docs:
        for name, count in sorted(docs.items()):
            st.write(f"- {name} ({count} chunks)")
        if st.button("Clear all documents"):
            clear_all()
            st.session_state.report = []
            st.rerun()  # redraw so the list above becomes empty
    else:
        st.caption("No documents yet.")


# ---------- Main area: traces or chat ----------
if view == "Traces":
    show_traces()
    st.stop()  # skip the chat below; the conversation stays in session_state

st.title("Chat with your documents")
if not docs:
    st.info("Upload a document in the sidebar to get started.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Redraw the whole conversation (Streamlit starts from a blank page each run).
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            show_reply(msg)
        else:
            st.markdown(msg["content"])

if question := st.chat_input("Ask about your documents"):
    # The agent only needs role + content, not our sources/searched extras.
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner(f"Thinking ({model})..."), use_model(model):
                result = run_message(question, history)  # splits multi-question messages
        except ConnectionError:
            st.error(OLLAMA_DOWN)
            st.stop()  # don't save a half-finished turn
        except ResponseError as e:  # Ollama is running but refused, e.g. model not pulled
            st.error(f"Ollama returned an error: {e.error}")
            st.stop()

        reply = {"role": "assistant", "content": result["answer"],
                 "sources": result["sources"], "searched": result["searched"],
                 "parts": [{"question": p["question"], "answer": p["answer"],
                            "sources": p["sources"], "searched": p["searched"]} for p in result["parts"]]}
        show_reply(reply)

    st.session_state.messages += [{"role": "user", "content": question}, reply]
