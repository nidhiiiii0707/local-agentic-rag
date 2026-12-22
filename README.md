# Local Agentic RAG

Chat with your own PDFs and text files, fully offline. Upload documents, ask questions, and get answers grounded in those documents, with the source chunks shown under every answer. When the documents don't contain the answer, it says so instead of guessing.

Built from scratch as a learning project, one stage at a time, and measured with a small eval suite at every step.

**Stack:** Python 3.11 · [Ollama](https://ollama.com) (`embeddinggemma` for embeddings, `qwen2.5:7b` for chat by default) · ChromaDB · pdfplumber · Streamlit. Runs on a laptop RTX 4050 with 6 GB of VRAM.

## Features

- **Agentic retrieval:** the model decides whether a message needs the documents and writes its own search queries (up to 3 searches).
- **Grounded answers:** answers use only retrieved text and cite chunks like `[report.pdf #4]`. Citations that point at chunks it never retrieved are removed in code.
- **"I don't know" when appropriate:** a similarity cutoff rejects off-topic questions, and the answer prompt rejects on-topic questions the documents don't answer.
- **Table-aware PDF parsing:** tables become Markdown plus one chunk per row. When a row is retrieved, its whole table comes along too.
- **Observability:** every question is traced (router decision, searches, scores, chunks filtered out, refusal source, per-step latency) to `traces.jsonl`, with a Traces view in the app.
- **Evals:** 18 test cases run against a throwaway database, reporting retrieval hit rate, refusal accuracy, and answer correctness, and flagging regressions against the previous run.
- **Swappable chat model:** every LLM call goes through one function (`llm.chat`). A sidebar dropdown switches models per session.

## Why fully local

- **Privacy:** documents never leave the machine. There are no API keys and nothing to leak.
- **Cost:** free to run, however many questions you ask or evals you run.
- **Learning:** with a small model, every weakness (hallucination, ignored instructions, bad citations) shows up clearly and has to be designed around, not hidden by a large hosted model.

## Architecture

```
                 INGESTION (on upload)
  file.pdf / file.txt
        │
        ▼
  ingest/ parsers ──► elements: {type: text|table, text, metadata: {source, page}}
  (pdfplumber: page text outside tables + each table as Markdown)
        │
        ▼
  ingest/chunker ──► text chunks (500 chars, 100 overlap, per page)
                     table chunks (whole table, header repeated if split)
                     table_row chunks ("Column: value; ..." one per row)
        │
        ▼
  embeddinggemma ──► ChromaDB (chroma_db/)  vector + text + {source, page, type, table_id}


                 QUESTION (per message)
  user message
        │
        ▼
  1. ROUTER (chat call) ── small talk? ──► friendly reply, no search
        │ needs documents
        ▼
  2. AGENT LOOP (chat call + search_documents tool, ≤3 calls)
        │  each search: embed query ► ChromaDB top-3 ► drop score < 0.35
        ▼
  2b. PARENT RETRIEVAL: for each retrieved table_row, add its whole table
        │
        ├── no chunks left ──► "I don't know based on the provided documents."  (code)
        ▼
  3. ANSWER (chat call, NO tools, grounded prompt + labelled context)
        │
        ▼
  strip unverified citations ──► answer + sources ──► Streamlit UI
        │
        └──► trace ──► traces.jsonl
```

## Setup (Windows)

1. **Install Ollama** from [ollama.com/download](https://ollama.com/download). It runs in the background after installing. If the `ollama` command isn't found, open a new terminal.
2. **Pull the models** (about 5.5 GB in total):
   ```powershell
   ollama pull embeddinggemma
   ollama pull qwen2.5:7b
   ollama pull llama3.2        # optional: about 4x faster, less accurate (see evals)
   ```
3. **Create the environment** in the project folder:
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
   If PowerShell blocks `activate`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
4. **Run the app:**
   ```powershell
   streamlit run app.py
   ```
   It opens at http://localhost:8501. Upload `sample.txt` and `test_table.pdf` (both included), click **Add to knowledge base**, and ask away.

To use a different default model, change `CHAT_MODEL` in `config.py`, or pick one in the sidebar for the current session.

## Running the evals

```powershell
python run_evals.py
```

This indexes `sample.txt` and `test_table.pdf` into a **temporary** database (your `chroma_db` is never touched), runs the 18 cases in `evals/cases.json` through the real agent, and prints:

- **Retrieval hit rate:** the expected fact was in a chunk the model saw.
- **Refusal accuracy:** it refused exactly when it should.
- **Answer correctness:** the expected fact is in the answer, or it correctly refused.
- A **failures table** showing what was retrieved for each failure, and **changes since the previous run**, so regressions stand out.

It takes about 1 minute with `llama3.2` and about 2–3 minutes with `qwen2.5:7b`. Per-case results go to `evals/last_run.json` and traces to `evals/last_run_traces.jsonl`.

## What I learned

### 1. Small models hallucinate when context arrives as a tool result
My first agent did everything in one prompt with the search tool attached. Asked "How tall was the Pharos of Alexandria in meters?", llama3.2 answered **"approximately 120–130 meters [sample.txt #0]"**. That number isn't in the document, and the citation made it look grounded. The same model refused correctly when the context sat in the user message next to the rules. So I split the work into three calls with one job each: a **router** (small talk or documents?), an **agent** that only decides what to search, and an **answer step with no tools** that uses the grounded prompt. The hallucination went away.

### 2. The cutoff and the prompt catch different mistakes
- The **score cutoff** (0.35) catches *off-topic* questions. "Chocolate chip cookie recipe" scores about 0.05, so nothing reaches the model and the code refuses.
- The **grounded prompt** catches *on-topic but unanswerable* questions. "Pharos height" and "lighthouse cost" retrieve real lighthouse chunks (0.40–0.46) that don't contain the answer, so only the model can tell.
- Lowering the cutoff to **0.30** raised the retrieval hit rate (11 → 12 of 13) but **lowered correctness** (15 → 14). A should-refuse case stopped refusing, and an honest "I don't know" became a confident wrong answer. The cutoff is a dial between *refusing too often* and *letting weak context lead the model astray*. For a document assistant, I kept the side that refuses.

### 3. Citations from 3B models are unreliable
llama3.2 often cited the wrong chunk or added a citation to its own "I don't know". The code can't add correct citations, but it can remove impossible ones: any `[file #N]` that wasn't among the retrieved chunks is deleted before the answer is shown.

### 4. One vector per large table blurs it
A 12-row table stored as one chunk scored **0.25** for "height of Hollin Sound?", below the cutoff, so the answer was "I don't know". One vector has to summarise all 12 rows, so it matches no single row well. The same row on its own, written as `Station: Hollin Sound; Height (m): 26; ...`, scored **0.61**. So each table is now stored both whole and **row by row**, and when a row is retrieved its whole table is added to the context (**parent retrieval**), linked by a `table_id`.

### 5. Ranking questions need computation, not retrieval
"Which station is the tallest?" and "Which station was automated first?" need every row compared. Similarity search can't do that, and even with the whole table in context, llama3.2 picked the wrong row. The 7–8B models got "tallest" right but still failed "automated first". qwen2.5:7b answered it **confidently and wrongly** with a citation, while the llama models refused. The real fix is a tool that sorts or filters the table in code, not a bigger prompt.

### 6. Eval results

All runs: 18 cases (13 with an expected fact, 4 should-refuse, 1 small talk).

| Run | Chat model | Retrieval hit | Refusal accuracy | Correct | Latency |
|---|---|---|---|---|---|
| Row chunks, cutoff 0.35 (baseline) | llama3.2 | 10/13 | 16/18 | 15/18 | ~1.0 s mean |
| + parent-table retrieval | llama3.2 | 11/13 | 16/18 | 15/18 | ~1.3 s mean |
| + parent retrieval, cutoff 0.30 | llama3.2 | 12/13 | 16/18 | **14/18** (a refusal broke) | ~1.4 s mean |
| Model comparison (parents, 0.35) | llama3.2 | 11/13 | 16/18 | 15/18 | 1.5 s median |
| | **qwen2.5:7b** | **13/13** | **18/18** | **17/18** | 5.9 s median |
| | llama3.1:8b | 11/13 | 16/18 | 16/18 | 5.9 s median |

- **Default model: qwen2.5:7b.** It had the best scores and no broken refusals. It also wrote better search queries, so it fixed a retrieval failure without any change to the retrieval code. On 6 GB of VRAM, only about 80% of it fits on the GPU, so it is about 4x slower than llama3.2.
- **Limitations:** 18 cases is small (each case is about 5.5 points). Correctness is **substring matching** (expected "26" in the answer), so it can't judge wording and may occasionally pass by accident. Pass/fail also can't tell an honest refusal from a confident wrong answer, which I had to check by reading the answers. Latency numbers come from different sessions, and the first question pays the model-loading cost.

## Project layout

| Path | What it is |
|---|---|
| `app.py` | Streamlit UI: upload, chat with sources, model dropdown, traces view |
| `config.py` | All settings: models, chunk sizes, cutoff, paths |
| `llm.py` | The only code that calls a chat model (`chat`, `use_model`) |
| `ingest/` | File parsers (`pdf_parser`, `txt_parser`), table helpers, chunker |
| `stage1_embed.py` … `stage5_agent.py` | The pipeline, in the order it was built: embed → store → search → answer → agent |
| `tracing.py` | Write and read `traces.jsonl` |
| `run_evals.py`, `evals/cases.json` | The eval suite |
| `make_test_pdf.py` | Regenerates `test_table.pdf` (fictional data, so models can't answer from memory) |
| `phaseA_compare.py` | Demo: old (pypdf) vs new (pdfplumber + table chunks) parsing on the same question |
| `sample.txt`, `test_table.pdf` | Test documents used by the evals |

Each stage file still runs on its own, e.g. `python stage3_search.py "Who introduced the Fresnel lens?"`.

## Known limitations

- **Scanned PDFs** (images of pages) have no text layer and are skipped with a warning. OCR is not implemented.
- **Borderless tables** aren't detected by pdfplumber. Their content is stored as plain text instead.
- Documents are identified by **filename**, so two different files with the same name overwrite each other.
- Text chunks don't cross page boundaries, so a sentence split across two pages is split across two chunks.
