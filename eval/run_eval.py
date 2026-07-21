"""Run FinanceBench questions through the agent and record raw results.
Judging is a separate step (eval/judge.py) """

import argparse
import json
import time
from pathlib import Path

from finagent.graph.build import build_graph
from finagent.graph.state import AgentState

DATASET = Path("eval/datasets/financebench_open_source.jsonl")
RESULTS_DIR = Path("eval/results")

def load_questions(only_docs: set[str] | None = None) -> list[dict]:
    rows = []
    with DATASET.open() as f:
        for line in f:
            row = json.loads(line)
            if only_docs is None or row["doc_name"] in only_docs:
                rows.append(row)
    return rows

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--docs", nargs="*",
                        default=["AMD_2022_10K", "AMERICANEXPRESS_2022_10K", "BOEING_2022_10K",
        "PEPSICO_2022_10K", "AMCOR_2023_10K", "3M_2022_10K", "AES_2022_10K",
        "BESTBUY_2023_10K", "CVSHEALTH_2022_10K", "JOHNSON_JOHNSON_2022_10K"])
    args = parser.parse_args()

    questions = load_questions(set(args.docs) if args.docs else None)
    if args.limit:
        questions = questions[:args.limit]
    print(f"running {len(questions)} questions")

    graph = build_graph()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"

    with out_path.open("w") as out:
        for i, q in enumerate(questions, 1):
            time.sleep(10)
            t0 = time.time()
            try:
                final = graph.invoke(AgentState(question=q["question"],
                                                doc_name=q["doc_name"]))
                record = {
                    "id": q.get("financebench_id", i),
                    "question": q["question"],
                    "gold": q["answer"],
                    "gold_pages": [e.get("evidence_page_num") for e in q.get("evidence", [])],
                    "dataset_type": q.get("question_type"),  # dataset's taxonomy
                    "predicted": final.get("answer"),
                    "refused": final.get("refused", False),
                    "agent_type": final.get("question_type"),  # our router's taxonomy
                    "retrieval_attempts": final.get("retrieval_attempts"),
                    "calc_attempts": final.get("calc_attempts"),
                    "latency_s": round(time.time() - t0, 1),
                    "error": None,
                    "doc_name": q["doc_name"],
                    "retrieved_pages": sorted({c.page for c in final.get("chunks", [])}),
                }
            except Exception as exc:
                record = {"id": q.get("financebench_id", i),
                          "question": q["question"], "gold": q["answer"],
                          "predicted": None, "refused": False,
                          "error": f"{type(exc).__name__}: {exc}",
                          "latency_s": round(time.time() - t0, 1)}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(questions)}] {record['latency_s']}s "
                  f"{'ERROR' if record['error'] else 'ok'}")

    print(f"\nresults → {out_path}")


if __name__ == "__main__":
    main()