# Single place for model settings. Every other file imports from here,
# so swapping models means editing one line.

# Embeddings always stay local. Don't change this after you've stored
# vectors: vectors from different models can't be compared.
EMBED_MODEL = "embeddinggemma"

# Default chat model. Every LLM call goes through llm.chat(), which reads
# this, so it can later point at a hosted API without touching the rest.
#
# Chosen with run_evals.py (18 cases, RTX 4050 6 GB):
#   llama3.2     15/18, median 1.5s  (fits fully on the GPU)
#   qwen2.5:7b   17/18, median 5.9s  (81% on GPU) <- best, no broken refusals
#   llama3.1:8b  16/18, median 5.9s  (75% on GPU)
# The app's sidebar can switch models per session.
CHAT_MODEL = "qwen2.5:7b"

# Chunking, measured in characters (roughly 4 characters = 1 token).
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100  # must be smaller than CHUNK_SIZE
# Tables stay whole up to this size, then split by rows (header repeated).
# Bigger than CHUNK_SIZE because a table is only useful with its header.
TABLE_MAX_CHARS = 1500

# OCR for PDF pages with no usable text layer (ingest/ocr.py, CPU only).
# Confidence is RapidOCR's per-line score (0-1), averaged over the page.
OCR_DPI = 200              # render resolution: higher reads small print better, but slower
OCR_WARN_CONFIDENCE = 0.80 # below this: indexed, but the upload message warns
OCR_MIN_CONFIDENCE = 0.50  # below this: page skipped and reported, not indexed

# Vector database: a folder on disk, created automatically.
DB_PATH = "chroma_db"
COLLECTION_NAME = "documents"

# Agent (Stage 5).
# Tested 0.30 vs 0.35 with run_evals.py: 0.30 broke a should-refuse case
# (Pharos height) and turned an honest refusal into a wrong answer.
SCORE_THRESHOLD = 0.35  # hits below this similarity are treated as irrelevant
MAX_TOOL_CALLS = 3      # stop the agent from searching forever (per question)
# Split messages that contain several questions and answer each one with
# its own agent run, sources and refusal (see multi_question.py).
SPLIT_QUESTIONS = True
MAX_QUESTIONS = 6       # more than this in one message: treat it as one question

# Observability: one JSON line per question answered by the agent.
TRACE_PATH = "traces.jsonl"
