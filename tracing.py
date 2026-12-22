"""Save and load agent traces as JSON Lines: one JSON object per line.

JSONL suits logs: appending a trace is just writing one more line, and a
half-written last line (e.g. after a crash) only spoils that one trace.
"""
import json
from pathlib import Path


def append_trace(trace: dict, path: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")


def load_traces(path: str, limit: int = 20) -> list[dict]:
    """The last `limit` traces, oldest first. Unreadable lines are skipped."""
    p = Path(path)
    if not p.exists():
        return []
    traces = []
    for line in p.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            traces.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return traces
