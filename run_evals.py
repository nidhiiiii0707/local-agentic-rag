"""Run evals/cases.json through the real agent and score it.

Uses a temporary database (your chroma_db is never touched) holding only
the test documents, so results don't depend on what you've uploaded.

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
from config import CHAT_MODEL, SCORE_THRESHOLD
from llm import use_model
from stage5_agent import is_refusal, run_agent

CASES = Path("evals/cases.json")
DOCUMENTS = ["sample.txt", "test_table.pdf"]


def facts_of(case: dict) -> list[str]:
    """expected_fact may be null, one string, or a list (every item must appear)."""
    fact = case["expected_fact"]
    return [] if fact is None else [fact] if isinstance(fact, str) else fact


def run_case(case: dict, traces: Path) -> dict:
    r = run_agent(case["question"], trace_file=str(traces))
    answer, facts = r["answer"], facts_of(case)
    refused = is_refusal(answer)

    # Retrieval hit: was every expected fact in some chunk the model saw?
    # (None for cases without a fact, e.g. "should refuse" cases.)
    seen = " ".join(h["text"] for h in r["sources"]).lower()
    hit = None if not facts else all(f.lower() in seen for f in facts)

    if case["should_refuse"]:
        correct, problem = refused, "should have refused"
    elif refused:
        correct, problem = False, "refused wrongly"
    elif facts:
        correct, problem = all(f.lower() in answer.lower() for f in facts), "wrong answer"
    else:
        correct, problem = True, ""
    if not correct and hit is False:
        problem += ", fact not retrieved"

    return {
        **case,
        "answer": answer,
        "refused": refused,
        "retrieval_hit": hit,
        "correct": correct,
        "problem": "" if correct else problem,
        "refusal_source": r["trace"]["refusal"],
        "seconds": r["trace"]["latency_s"].get("total"),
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
    print("Refusal accuracy   :", percent(sum(r["refused"] == r["should_refuse"] for r in results), len(results)),
          " (refused exactly when it should)")
    print("Answer correctness :", percent(sum(r["correct"] for r in results), len(results)))
    print(f"Latency            : median {seconds[len(seconds) // 2]:.1f}s, "
          f"mean {sum(seconds) / len(seconds):.1f}s per question")

    failures = [r for r in results if not r["correct"]]
    print(f"\n=== FAILURES ({len(failures)}) ===")
    if not failures:
        return
    print(f"{'ID':4} {'PROBLEM':38} {'EXPECTED':16} ANSWER")
    for r in failures:
        expected = ", ".join(facts_of(r)) or ("(refuse)" if r["should_refuse"] else "-")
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
    print(f"Model = {model}, SCORE_THRESHOLD = {SCORE_THRESHOLD}, {len(cases)} cases")

    # Point the storage module at a throwaway folder. Search reads the same
    # setting, so the agent below only sees the test documents.
    db = tempfile.mkdtemp(prefix="rag_eval_")
    stage2_store.DB_PATH = db
    for doc in DOCUMENTS:
        print(f"Indexed {doc}: {stage2_store.store_document(doc)} chunks")
    traces.unlink(missing_ok=True)

    results = []
    with use_model(model):
        for i, case in enumerate(cases, start=1):
            result = run_case(case, traces)  # every case runs, even after failures
            results.append(result)
            print(f"[{i:2}/{len(cases)}] {'PASS' if result['correct'] else 'FAIL'}  "
                  f"{case['id']:4} {case['question']}")

    results_path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    report(results)
    report_changes(results, previous)
    print(f"\nDetails: {results_path}  |  traces: {traces}")
    shutil.rmtree(db, ignore_errors=True)  # Chroma may still hold files open on Windows; fine


if __name__ == "__main__":
    main()
