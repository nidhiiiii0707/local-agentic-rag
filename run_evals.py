"""Run evals/cases.json through the real agent and score it.

Uses temporary databases (your chroma_db is never touched) holding only
the test documents, so results don't depend on what you've uploaded.
A case may list its own "documents" (e.g. only the scanned PDF); each
distinct document set gets its own temporary database.

Run:     python run_evals.py                   (uses CHAT_MODEL from config.py)
         python run_evals.py --model llama3.2  (any installed Ollama model)
Outputs: evals/last_run_<model>.json (per-case results) and
         evals/last_run_<model>_traces.jsonl. One file per model, so
         "changes since previous run" always compares a model with itself.
"""
import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import stage2_store
from config import CHAT_MODEL, SCORE_THRESHOLD, SPLIT_QUESTIONS
from llm import use_model
from multi_question import run_message
from stage5_agent import is_refusal

CASES = Path("evals/cases.json")
DOCUMENTS = ["sample.txt", "test_table.pdf"]


def facts_of(spec: dict) -> list[str]:
    """expected_fact may be null, one string, or a list (every item must appear)."""
    fact = spec.get("expected_fact")
    return [] if fact is None else [fact] if isinstance(fact, str) else fact


def expectations(case: dict) -> list[dict]:
    """One {expected_fact, should_refuse} per question. Multi-question cases list "parts"."""
    return case.get("parts") or [{"expected_fact": case.get("expected_fact"),
                                   "should_refuse": case["should_refuse"]}]


def score(answer: str, sources: list[dict], spec: dict) -> dict:
    """Score one answer against one expectation."""
    facts, refused = facts_of(spec), is_refusal(answer)
    # Retrieval hit: was every expected fact in some chunk the model saw?
    # (None for cases without a fact, e.g. "should refuse" cases.)
    seen = " ".join(h["text"] for h in sources).lower()
    hit = None if not facts else all(f.lower() in seen for f in facts)

    if spec["should_refuse"]:
        correct, problem = refused, "should have refused"
    elif refused:
        correct, problem = False, "refused wrongly"
    elif facts:
        correct, problem = all(f.lower() in answer.lower() for f in facts), "wrong answer"
    else:
        correct, problem = True, ""
    if not correct and hit is False:
        problem += ", fact not retrieved"
    return {"correct": correct, "refusal_ok": refused == spec["should_refuse"],
            "hit": hit, "problem": "" if correct else problem}


def run_case(case: dict, traces: Path) -> dict:
    r = run_message(case["question"], trace_file=str(traces))
    specs, parts = expectations(case), r["parts"]

    if len(parts) == len(specs):
        # Each question is scored against its OWN answer and sources.
        scores = [score(p["answer"], p["sources"], s) for p, s in zip(parts, specs)]
        hits = [s["hit"] for s in scores if s["hit"] is not None]
        problems = [f"part {k}: {s['problem']}" if len(specs) > 1 else s["problem"]
                    for k, s in enumerate(scores, start=1) if s["problem"]]
        result = {"correct": all(s["correct"] for s in scores),
                  "refusal_ok": all(s["refusal_ok"] for s in scores),
                  "retrieval_hit": all(hits) if hits else None,
                  "problem": "; ".join(problems)}
    else:
        # Not split into the expected questions: per-question sources and
        # refusals don't exist, so the case fails. Note whether the combined
        # answer still contained the facts, for diagnosis.
        found = sum(all(f.lower() in r["answer"].lower() for f in facts_of(s)) for s in specs if facts_of(s))
        wanted = sum(1 for s in specs if facts_of(s))
        result = {"correct": False, "refusal_ok": False, "retrieval_hit": None,
                  "problem": f"answered as {len(parts)} part(s), expected {len(specs)} "
                             f"(facts in combined answer: {found}/{wanted})"}

    return {
        **case,
        **result,
        "answer": r["answer"],
        "split": r["split"],
        "part_answers": [p["answer"] for p in parts],
        "refusal_source": [p["trace"]["refusal"] for p in parts],
        "seconds": sum(p["trace"]["latency_s"].get("total", 0) for p in parts),
        "retrieved": [f"{h['source']} #{h['chunk']} {h['type']} {h['score']:.2f}" for h in r["sources"]],
    }


def percent(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def report(results: list[dict]) -> None:
    with_fact = [r for r in results if r["retrieval_hit"] is not None]
    seconds = sorted(r["seconds"] for r in results)
    print("\n=== SUMMARY ===")
    print("Retrieval hit rate :", percent(sum(r["retrieval_hit"] for r in with_fact), len(with_fact)),
          " (cases with an expected fact)")
    print("Refusal accuracy   :", percent(sum(r["refusal_ok"] for r in results), len(results)),
          " (refused exactly when it should, every question in the case)")
    print("Answer correctness :", percent(sum(r["correct"] for r in results), len(results)))
    print(f"Latency            : median {seconds[len(seconds) // 2]:.1f}s, "
          f"mean {sum(seconds) / len(seconds):.1f}s per question")
    # Subsets, so a change to one feature can be read without the noise of the rest.
    for name, keep in [("Held-out cases", lambda r: r.get("held_out")),
                       ("Own-document cases", lambda r: "documents" in r)]:
        subset = [r for r in results if keep(r)]
        if subset:
            print(f"{name:19}:", percent(sum(r["correct"] for r in subset), len(subset)), "correct")

    failures = [r for r in results if not r["correct"]]
    print(f"\n=== FAILURES ({len(failures)}) ===")
    if not failures:
        return
    print(f"{'ID':4} {'PROBLEM':38} {'EXPECTED':16} ANSWER")
    for r in failures:
        expected = " | ".join(", ".join(facts_of(s)) or ("(refuse)" if s["should_refuse"] else "-")
                              for s in expectations(r))
        answer = " ".join(r["answer"].split())
        print(f"{r['id']:4} {r['problem']:38} {expected[:16]:16} {answer[:70]}")
        print(f"{'':4} Q: {r['question']}")
        print(f"{'':4} retrieved: {', '.join(r['retrieved']) or 'nothing passed the cutoff'}\n")


def report_changes(results: list[dict], previous: dict[str, dict]) -> None:
    """Compare pass/fail per case with this model's previous run, so regressions stand out."""
    print("\n=== CHANGES SINCE PREVIOUS RUN (same model) ===")
    if not previous:
        print("(no previous run to compare with)")
        return
    old_score = sum(r["correct"] for r in previous.values())
    print(f"Previous run: {old_score}/{len(previous)} correct")
    changed = [r for r in results if r["id"] in previous and r["correct"] != previous[r["id"]]["correct"]]
    for r in changed:
        flip = "FAIL -> PASS" if r["correct"] else "PASS -> FAIL  <-- GOT WORSE"
        print(f"{r['id']:4} {flip:28} {r['question']}")
    new = [r["id"] for r in results if r["id"] not in previous]
    if new:
        print(f"New cases (no previous result): {', '.join(new)}")
    if not changed:
        print("No existing case changed between pass and fail.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # model output may hold any character
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=CHAT_MODEL, help=f"chat model to test (default {CHAT_MODEL})")
    model = parser.parse_args().model

    safe = re.sub(r"[^\w.-]+", "-", model)  # "qwen2.5:7b" -> "qwen2.5-7b", safe for filenames
    results_path = Path(f"evals/last_run_{safe}.json")
    traces = Path(f"evals/last_run_{safe}_traces.jsonl")
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    # Load the last results BEFORE this run overwrites them.
    previous = ({r["id"]: r for r in json.loads(results_path.read_text(encoding="utf-8"))}
                if results_path.exists() else {})
    print(f"Model = {model}, SCORE_THRESHOLD = {SCORE_THRESHOLD}, "
          f"SPLIT_QUESTIONS = {SPLIT_QUESTIONS}, {len(cases)} cases")

    # One throwaway database per document set. A case can name its own
    # "documents" (e.g. the scanned PDF ALONE, so answers can't leak in from
    # the text-layer copy of the same report). Search reads
    # stage2_store.DB_PATH on every call, so switching it switches databases.
    dbs: dict[tuple, str] = {}
    for docs in dict.fromkeys(tuple(c.get("documents", DOCUMENTS)) for c in cases):
        dbs[docs] = stage2_store.DB_PATH = tempfile.mkdtemp(prefix="rag_eval_")
        for doc in docs:
            print(f"Indexed {doc}: {stage2_store.store_document(doc)} chunks")
    traces.unlink(missing_ok=True)

    results = []
    with use_model(model):
        for i, case in enumerate(cases, start=1):
            stage2_store.DB_PATH = dbs[tuple(case.get("documents", DOCUMENTS))]
            result = run_case(case, traces)  # every case runs, even after failures
            results.append(result)
            print(f"[{i:2}/{len(cases)}] {'PASS' if result['correct'] else 'FAIL'}  "
                  f"{case['id']:4} {case['question']}")

    results_path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    report(results)
    report_changes(results, previous)
    print(f"\nDetails: {results_path}  |  traces: {traces}")
    for db in dbs.values():
        shutil.rmtree(db, ignore_errors=True)  # Chroma may still hold files open on Windows; fine


if __name__ == "__main__":
    main()
